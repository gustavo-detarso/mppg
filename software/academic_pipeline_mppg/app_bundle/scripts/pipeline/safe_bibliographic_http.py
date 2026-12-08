"""Transporte GET bibliográfico: destinos públicos, DNS fixado por conexão e limites.

Não usa proxies ambientais, cookies ou credenciais implícitas. Não se aplica ao
cliente de IA. A validação DNS não substitui firewall/isolamento de rede.
"""
from __future__ import annotations

from dataclasses import dataclass
from email.message import Message
import http.client
import ipaddress
import math
import re
import socket
import ssl
import time
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, quote, urljoin, urlsplit

PDF_LIMIT = 64 * 1024 * 1024
METADATA_LIMIT = 16 * 1024 * 1024
HTML_LIMIT = 4_000_000
REDIRECT_LIMIT = 5
_PUBLIC_HEADERS = frozenset({'accept', 'user-agent', 'accept-language'})
_SECRET_QUERY = frozenset({'apikey', 'key', 'token', 'insttoken', 'accesstoken', 'authorization', 'password', 'secret', 'email', 'mailto', 'signature', 'sig', 'credential', 'xamzcredential', 'xamzsignature', 'xgoogcredential', 'xgoogsignature'})
_REDIRECTS = frozenset({301, 302, 303, 307, 308})


class NetworkPolicyError(ValueError):
    """Recusa permanente: não deve disparar retry de rede."""


@dataclass(frozen=True)
class Endpoint:
    scheme: str
    host: str
    port: int
    target: str
    url: str
    secret_query: bool

    @property
    def origin(self):
        return self.scheme, self.host, self.port


def _public_ip(value):
    ip = ipaddress.ip_address(value)
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return False  # não depender da interpretação do SO
        if ip not in ipaddress.ip_network('2000::/3') or ip in ipaddress.ip_network('2001::/23') or ip in ipaddress.ip_network('3fff::/20') or ip.sixtofour or ip.teredo:
            return False
    return bool(ip.is_global and not (ip.is_multicast or ip.is_reserved or ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_private))


def endpoint(url: str) -> Endpoint:
    if not isinstance(url, str) or not url or len(url) > 16384 or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url) or '\\' in url:
        raise NetworkPolicyError('URL bibliográfica inválida.')
    try:
        u = urlsplit(url)
        scheme = u.scheme.lower()
        if scheme not in ('http', 'https') or not u.hostname or '@' in u.netloc or '%' in u.netloc:
            raise ValueError()
        host = u.hostname.rstrip('.').encode('idna').decode('ascii').lower()
        port = u.port if u.port is not None else (443 if scheme == 'https' else 80)
        if port != (443 if scheme == 'https' else 80):
            raise ValueError()
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            if len(host) > 253 or '.' not in host or not all(re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', x) for x in host.split('.')):
                raise ValueError()
        else:
            if not _public_ip(str(ip)):
                raise ValueError()
        path = quote(u.path or '/', safe="/%:@!$&'()*+,;=-._~")
        query = quote(u.query, safe="%/?@:!$&'()*+,;=-._~[]")
        target = path + ('?' + query if query else '')
        # Nunca retornar fragmentos; não alterar o query enviado ao servidor.
        canonical = f'{scheme}://{("[" + host + "]") if ":" in host else host}{target}'
        secret = any(re.sub(r'[^a-z0-9]', '', k.casefold()) in _SECRET_QUERY for k, _ in parse_qsl(query, keep_blank_values=True, max_num_fields=2048))
        return Endpoint(scheme, host, port, target, canonical, secret)
    except (ValueError, UnicodeError):
        raise NetworkPolicyError('URL, host ou porta bibliográfica recusados.') from None


def _resolve(ep):
    try:
        answers = socket.getaddrinfo(ep.host, ep.port, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    except OSError:
        raise URLError('Falha de resolução DNS bibliográfica.') from None
    if not answers:
        raise URLError('DNS sem endereços bibliográficos.')
    # Falha fechada inclusive para respostas mistas público/privado.
    result = []
    for family, kind, proto, _, addr in answers:
        try:
            valid = family in (socket.AF_INET, socket.AF_INET6) and _public_ip(addr[0]) and addr[1] == ep.port and (family != socket.AF_INET6 or addr[3] == 0)
        except (ValueError, IndexError, TypeError):
            valid = False
        if not valid:
            raise NetworkPolicyError('DNS retornou destino não público ou inválido.')
        item = (family, kind, proto, addr)
        if item not in result:
            result.append(item)
    return result


def _remaining(deadline):
    remain = deadline - time.monotonic()
    if remain <= 0:
        raise TimeoutError('Tempo esgotado na operação bibliográfica.')
    return remain


def _connect_pinned(addresses, deadline):
    for family, kind, proto, addr in addresses:
        s = socket.socket(family, kind, proto)
        try:
            s.settimeout(_remaining(deadline))
            # sockaddr numérico previamente validado: não resolver o hostname novamente.
            s.connect(addr)
            if ipaddress.ip_address(s.getpeername()[0]) != ipaddress.ip_address(addr[0]):
                raise NetworkPolicyError('Par remoto diverge do endereço DNS validado.')
            return s
        except NetworkPolicyError:
            s.close()
            raise
        except OSError:
            s.close()
    _remaining(deadline)
    raise URLError('Não foi possível conectar aos endereços públicos validados.')


def _headers(headers):
    result = {}
    for key, val in (headers or {}).items():
        name = str(key).lower()
        if not re.fullmatch(r'[a-z0-9!#$%&\'*+.^_`|~-]+', name) or name in result or name in {'host','connection','content-length','transfer-encoding','proxy-authorization','proxy-connection','cookie','accept-encoding','range','referer','origin','upgrade','expect','te','trailer'}:
            raise NetworkPolicyError('Cabeçalho bibliográfico recusado.')
        if not isinstance(val, str) or any(ord(c) < 32 or ord(c) == 127 for c in val):
            raise NetworkPolicyError('Valor de cabeçalho bibliográfico inválido.')
        result[name] = val
    result.setdefault('user-agent', 'AcademicPipelineMPPG/1.0')
    return result


def _request_once(ep, headers, deadline, max_bytes):
    addresses = _resolve(ep)
    timeout = _remaining(deadline)
    if ep.scheme == 'https':
        conn = http.client.HTTPSConnection(ep.host, ep.port, timeout=timeout, context=ssl.create_default_context())
    else:
        conn = http.client.HTTPConnection(ep.host, ep.port, timeout=timeout)
    # HTTPConnection usa este hook para TCP; HTTPSConnection continua verificando
    # certificado/SNI pelo host original. Nenhum proxy, nenhum segundo DNS.
    conn._create_connection = lambda *_a, **_k: _connect_pinned(addresses, deadline)
    response = None
    try:
        conn.request('GET', ep.target, headers={**headers, 'Accept-Encoding': 'identity', 'Connection': 'close'})
        transport_socket = conn.sock
        if transport_socket is not None:
            transport_socket.settimeout(_remaining(deadline))
        response = conn.getresponse()
        status = response.status
        if status in _REDIRECTS:
            locations = response.headers.get_all('Location') or []
            if len(locations) != 1:
                raise NetworkPolicyError('Redirecionamento sem destino inequívoco.')
            return status, response.headers, b''
        if not 200 <= status < 300:
            # Não propagar corpo de erro/URL potencialmente contendo segredos.
            h = Message()
            retry = response.headers.get('Retry-After')
            if retry and len(retry) <= 128 and re.fullmatch(r'[0-9A-Za-z ,:+-]+', retry):
                h['Retry-After'] = retry
            # Mantém um indicador fixo do desafio SciELO, sem retornar corpo bruto.
            try:
                sample = response.read1(4096).lower() if status in (403, 503) else b''
            except (OSError, http.client.HTTPException):
                sample = b''
            detail = 'Bunny Shield' if any(x in sample for x in (b'bunny-shield', b'bunny shield', b'shield-challenge', b'establishing a secure connection')) else 'Falha HTTP bibliográfica'
            raise HTTPError(f'{ep.scheme}://{ep.host}/', status, detail, h, None)
        if status != 200:
            raise NetworkPolicyError('Resposta parcial ou sem corpo não aceita.')
        if (response.headers.get('Content-Encoding') or 'identity').lower().strip() != 'identity':
            raise NetworkPolicyError('Codificação comprimida não autorizada.')
        lengths = response.headers.get_all('Content-Length') or []
        transfers = response.headers.get_all('Transfer-Encoding') or []
        if len(lengths) > 1 or (lengths and not re.fullmatch(r'[0-9]+', lengths[0])) or (transfers and (lengths or transfers != ['chunked'])):
            raise NetworkPolicyError('Enquadramento HTTP ambíguo.')
        expected = int(lengths[0]) if lengths else None
        if expected is not None and expected > max_bytes:
            raise NetworkPolicyError('Resposta supera o limite de transferência.')
        data = bytearray()
        while not response.isclosed():
            remaining = _remaining(deadline)
            if transport_socket is not None:
                transport_socket.settimeout(remaining)
            part = response.read1(min(65536, max_bytes + 1 - len(data)))
            if not part:
                break
            data.extend(part)
            if len(data) > max_bytes:
                raise NetworkPolicyError('Resposta supera o limite de transferência.')
        if expected is not None and len(data) != expected:
            raise NetworkPolicyError('Resposta truncada.')
        return status, response.headers, bytes(data)
    except (HTTPError, URLError, NetworkPolicyError, TimeoutError):
        raise
    except (OSError, http.client.HTTPException, UnicodeError, ValueError):
        raise URLError('Falha de conexão ou protocolo bibliográfico.') from None
    finally:
        if response is not None:
            response.close()
        conn.close()


def get(url, *, headers=None, timeout=45, max_bytes=METADATA_LIMIT, max_redirects=REDIRECT_LIMIT):
    """Retorna (bytes, headers, URL final). GET sem efeitos de autenticação implícita.

    Credenciais nunca são encaminhadas para outra origem. Se uma consulta
    autenticada redirecionar a outra origem, a operação é recusada.
    """
    if not math.isfinite(timeout) or timeout <= 0 or type(max_bytes) is not int or not 0 < max_bytes <= PDF_LIMIT or type(max_redirects) is not int or not 0 <= max_redirects <= REDIRECT_LIMIT:
        raise NetworkPolicyError('Limites bibliográficos inválidos.')
    ep = endpoint(url)
    h = _headers(headers)
    deadline = time.monotonic() + timeout
    seen = set()
    confidential_chain = False
    for hop in range(max_redirects + 1):
        confidential = ep.secret_query or bool(set(h) - _PUBLIC_HEADERS)
        confidential_chain = confidential_chain or confidential
        if confidential and ep.scheme != 'https':
            raise NetworkPolicyError('Credenciais exigem HTTPS.')
        if any(k.startswith('x-els-') for k in h) and ep.origin != ('https', 'api.elsevier.com', 443):
            raise NetworkPolicyError('Credencial Elsevier fora da origem autorizada.')
        if ep.url in seen:
            raise NetworkPolicyError('Ciclo de redirecionamento bibliográfico.')
        seen.add(ep.url)
        status, response_headers, body = _request_once(ep, h, deadline, max_bytes)
        if status not in _REDIRECTS:
            return body, response_headers, ep.url
        if hop >= max_redirects:
            raise NetworkPolicyError('Limite de redirecionamentos atingido.')
        location = response_headers['Location']
        if not location or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in location) or '\\' in location:
            raise NetworkPolicyError('Destino de redirecionamento inválido.')
        next_ep = endpoint(urljoin(ep.url, location))
        if ep.scheme == 'https' and next_ep.scheme != 'https':
            raise NetworkPolicyError('Redirecionamento HTTPS para HTTP recusado.')
        if next_ep.origin != ep.origin:
            if confidential_chain:
                raise NetworkPolicyError('Redirecionamento autenticado para outra origem recusado.')
            # Não enviar User-Agent personalizado (pode conter email institucional).
            h = {'user-agent': 'AcademicPipelineMPPG/1.0', **({'accept': h['accept']} if 'accept' in h else {})}
        ep = next_ep
    raise NetworkPolicyError('Limite de redirecionamentos atingido.')
