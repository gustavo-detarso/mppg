"""Testes offline do transporte real: sockets e DNS simulados; nenhuma rede."""
from email.message import Message
from io import BytesIO
import socket
import ssl
from pathlib import Path
from urllib.error import HTTPError
import pytest
from app_bundle.scripts.pipeline import safe_bibliographic_http as net
from app_bundle.scripts.pipeline import (prisma_fulltext_garantido as full,
    prisma_baixar_fulltext_artigos as legacy, bibliography_manager as bib,
    prisma_busca_externa as external, prisma_pubmed_abstracts as pubmed)
from academic_pipeline import bibliographic_source_acquisition as directed

PUBLIC = '93.184.216.34'

def answer(ip=PUBLIC, port=443):
    if ':' in ip:
        return (socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP, '', (ip, port, 0, 0))
    return (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, '', (ip, port))

class FakeSocket:
    def __init__(self, wire, *, peer=None):
        self.wire = wire
        self.peer = peer
        self.sent = b''
        self.closed = False
        self.addr = None
    def settimeout(self, _): pass
    def setsockopt(self, *_): pass
    def connect(self, addr): self.addr = addr
    def getpeername(self): return self.peer or self.addr
    def sendall(self, data): self.sent += data
    def makefile(self, *_a, **_k): return BytesIO(self.wire)
    def close(self): self.closed = True

class MockWire:
    def __init__(self, monkeypatch, wires, *, hosts=None, peer=None):
        self.sockets = []
        self.resolutions = []
        self.sni = []
        self.wires = iter(wires)
        self.hosts = hosts or {}
        def resolve(host, port, **kwargs):
            self.resolutions.append((host, port))
            return [answer(ip,port) for ip in self.hosts.get(host,[PUBLIC])]
        def create(*args, **kwargs):
            sock = FakeSocket(next(self.wires), peer=peer)
            self.sockets.append(sock)
            return sock
        class TLS:
            check_hostname = True
            verify_mode = ssl.CERT_REQUIRED
            def wrap_socket(inner, sock, *, server_hostname):
                self.sni.append(server_hostname)
                return sock
        monkeypatch.setattr(net.socket, 'getaddrinfo', resolve)
        monkeypatch.setattr(net.socket, 'socket', create)
        monkeypatch.setattr(net.ssl, 'create_default_context', TLS)

def wire(body=b'{}', status='200 OK', headers=()):
    return ('HTTP/1.1 '+status+'\r\n' + ''.join(f'{k}: {v}\r\n' for k,v in headers) + '\r\n').encode()+body

def redirect(location):
    return wire(b'', '302 Found', [('Location',location),('Content-Length','0')])

@pytest.mark.parametrize('url', [
    'file:///etc/passwd','ftp://example.com/a','http://localhost/a', 'https://user:pw@example.com/a',
    'http://127.0.0.1/a','http://169.254.169.254/latest','http://10.0.0.1/', 'http://0.0.0.0/',
    'http://[::1]/','https://[::ffff:93.184.216.34]/','https://[fe80::1%25eth0]/',
    'https://example.com:8443/','http://example.com:443/','https://example.com\\@evil.test/',
    'https://example.com\n/','https://example.com /','https://example.com:bad/', 'https://%65xample.com/'
])
def test_reject_before_dns(url,monkeypatch):
    monkeypatch.setattr(net.socket,'getaddrinfo',lambda *_a,**_k: pytest.fail('DNS não deveria ser chamado'))
    with pytest.raises(net.NetworkPolicyError): net.get(url)

@pytest.mark.parametrize('ip', ['127.0.0.1','192.168.0.10','172.16.1.1','100.64.1.1','169.254.169.254','224.0.0.1','192.0.2.1','::1','fd00::1','::ffff:10.0.0.1','2002:7f00:1::','64:ff9b::a00:1','3fff::1'])
def test_dns_mixed_rejected(ip,monkeypatch):
    m=MockWire(monkeypatch,[],hosts={'example.com':[PUBLIC,ip]})
    with pytest.raises(net.NetworkPolicyError): net.get('https://example.com/a')
    assert not m.sockets

def test_dns_pin_tls_and_exact_query(monkeypatch):
    m=MockWire(monkeypatch,[wire(b'{}',headers=[('Content-Length','2')])])
    data,_,url=net.get('https://example.com:443/artigo?q=a%2Fb#fragment')
    assert data==b'{}' and url=='https://example.com/artigo?q=a%2Fb'
    assert m.resolutions==[('example.com',443)] and m.sni==['example.com']
    assert m.sockets[0].addr==(PUBLIC,443)
    assert b'GET /artigo?q=a%2Fb HTTP/1.1' in m.sockets[0].sent
    assert b'Host: example.com' in m.sockets[0].sent
    assert m.sockets[0].closed

def test_tls_default_verification():
    ctx=ssl.create_default_context()
    assert ctx.check_hostname and ctx.verify_mode==ssl.CERT_REQUIRED

def test_peer_mismatch(monkeypatch):
    m=MockWire(monkeypatch,[wire()],peer=('127.0.0.1',443))
    with pytest.raises(net.NetworkPolicyError): net.get('https://example.com/a')
    assert m.sockets[0].closed and not m.sockets[0].sent

def test_public_redirect_and_new_dns(monkeypatch):
    m=MockWire(monkeypatch,[redirect('https://cdn.example.com/p.pdf'),wire(b'%PDF',headers=[('Content-Length','4')])])
    result=net.get('https://example.com/a',headers={'User-Agent':'instituicao email@exemplo.com'})
    assert result[0]==b'%PDF'
    assert m.resolutions==[('example.com',443),('cdn.example.com',443)]
    assert b'email@exemplo.com' not in m.sockets[1].sent

@pytest.mark.parametrize('location',['http://example.com/b','file:///etc/passwd','https://127.0.0.1/a','https://example.com:444/a','https://user@other.example/a'])
def test_redirect_bad_destination(monkeypatch,location):
    m=MockWire(monkeypatch,[redirect(location)])
    with pytest.raises(net.NetworkPolicyError): net.get('https://example.com/a')
    assert len(m.sockets)==1

def test_redirect_dns_private(monkeypatch):
    m=MockWire(monkeypatch,[redirect('https://cdn.example.com/a')],hosts={'cdn.example.com':['10.0.0.1']})
    with pytest.raises(net.NetworkPolicyError): net.get('https://example.com/a')
    assert len(m.sockets)==1

def test_redirect_loop(monkeypatch):
    m=MockWire(monkeypatch,[redirect('/b'),redirect('/a')])
    with pytest.raises(net.NetworkPolicyError,match='Ciclo'): net.get('https://example.com/a')
    assert len(m.sockets)==2

def test_redirect_limit(monkeypatch):
    m=MockWire(monkeypatch,[redirect('/b')])
    with pytest.raises(net.NetworkPolicyError,match='Limite'): net.get('https://example.com/a',max_redirects=0)
    assert len(m.sockets)==1

@pytest.mark.parametrize('headers,url', [({'Authorization':'Bearer privado'},'https://example.com/a'),({'X-ApiKey':'privado'},'https://example.com/a'),({},'https://example.com/a?api%5Fkey=privado')])
def test_authenticated_redirect_refused(monkeypatch,headers,url):
    m=MockWire(monkeypatch,[redirect('https://cdn.example.com/a')])
    with pytest.raises(net.NetworkPolicyError) as e: net.get(url,headers=headers)
    assert len(m.sockets)==1 and 'privado' not in str(e.value)

def test_same_origin_auth(monkeypatch):
    m=MockWire(monkeypatch,[redirect('/b'),wire()])
    net.get('https://api.elsevier.com/a',headers={'X-ELS-APIKey':'sintetico'})
    assert all(b'x-els-apikey: sintetico' in s.sent for s in m.sockets)

@pytest.mark.parametrize('url,headers',[('https://api.elsevier.com.evil.test/a',{'X-ELS-APIKey':'x'}),('http://example.com/a',{'Authorization':'x'}),('http://example.com/a?token=x',{}),('https://example.com/a',{'Host':'127.0.0.1'}),('https://example.com/a',{'Cookie':'x'}),('https://example.com/a',{'X-Test':'a\r\nb'})])
def test_headers_and_credentials_initial(monkeypatch,url,headers):
    m=MockWire(monkeypatch,[])
    with pytest.raises(net.NetworkPolicyError): net.get(url,headers=headers)
    assert not m.resolutions

@pytest.mark.parametrize('response',[
    wire(b'12345',headers=[('Content-Length','5')]),
    wire(b'12345'),
    wire(b'5\r\n12345\r\n0\r\n\r\n',headers=[('Transfer-Encoding','chunked')]),
    wire(b'12',headers=[('Content-Length','4')]),
    wire(b'12',headers=[('Content-Length','2'),('Content-Length','2')]),
    wire(b'12',headers=[('Content-Encoding','gzip')]),
    wire(b'12',headers=[('Content-Length','2'),('Transfer-Encoding','chunked')]),
    wire(b'12','206 Partial Content'),
])
def test_body_bound_and_invalid(monkeypatch,response):
    m=MockWire(monkeypatch,[response])
    with pytest.raises(net.NetworkPolicyError): net.get('https://example.com/a',max_bytes=4)
    assert m.sockets[0].closed

@pytest.mark.parametrize('response',[wire(b'1234',headers=[('Content-Length','4')]),wire(b'1234'),wire(b'4\r\n1234\r\n0\r\n\r\n',headers=[('Transfer-Encoding','chunked')])])
def test_exact_bound_allowed(monkeypatch,response):
    MockWire(monkeypatch,[response]);assert net.get('https://example.com/a',max_bytes=4)[0]==b'1234'

def test_http_error_sanitized_and_retry_header(monkeypatch):
    MockWire(monkeypatch,[wire(b'private-secret Bunny Shield','403 Forbidden',[('Retry-After','10')])])
    with pytest.raises(HTTPError) as e: net.get('https://example.com/a?api_key=private-secret')
    assert e.value.code==403 and e.value.reason=='Bunny Shield' and e.value.headers['Retry-After']=='10'
    assert 'private-secret' not in str(e.value) and 'private-secret' not in e.value.url

def test_retry_contract(monkeypatch):
    m=MockWire(monkeypatch,[wire(b'secret','429 Too Many Requests',[('Retry-After','2')]),wire(b'{"ok":true}')])
    sleeps=[];calls=[]
    monkeypatch.setattr(external.time,'sleep',sleeps.append)
    result=external._request_json('https://example.com/a',http_retries=1,retryable_http_statuses=(429,),before_attempt=lambda:calls.append(1))
    assert result=={'ok':True} and sleeps==[2.0] and len(calls)==2

def test_policy_error_no_retry(monkeypatch):
    m=MockWire(monkeypatch,[])
    with pytest.raises(net.NetworkPolicyError): external._request_text('https://127.0.0.1/',http_retries=3)
    assert not m.sockets

@pytest.mark.parametrize('module,func,kwargs,expected',[(full,'fetch_json',{},{}),(legacy,'fetch_json',{},{}),(bib,'http_get_json',{},{}),(external,'_request_text',{},'{}'),(pubmed,'_default_request_text',{},'{}')])
def test_adapter_uses_transport(monkeypatch,module,func,kwargs,expected):
    calls=[]
    def get(url,**kw): calls.append((url,kw));return b'{}',Message(),url
    monkeypatch.setattr(module.safe_http,'get',get)
    assert getattr(module,func)('https://example.com/a',**kwargs)==expected
    assert len(calls)==1

def test_directed_html_uses_bounded_transport(monkeypatch,tmp_path):
    calls=[]
    def get(url,**kw): calls.append(kw); h=Message();h['Content-Type']='text/html';return b'<html>too short</html>',h,url
    monkeypatch.setattr(directed.safe_http,'get',get)
    assert not directed._html_fallback('https://example.com/a','titulo',tmp_path,tmp_path/'text.txt',1000)[0]
    assert calls[0]['max_bytes']==net.HTML_LIMIT

def test_fulltext_credential_scope(monkeypatch,tmp_path):
    from types import SimpleNamespace
    c=SimpleNamespace(pool_id=1,year='2024',title='title')
    candidates=[{'pdf_url':'https://elsevier.example/a.pdf','elsevier_api':'sciencedirect_landing'},{'pdf_url':'https://api.elsevier.com/content/article/a','elsevier_api':'article_retrieval'}]
    monkeypatch.setattr(full,'collect_all_pdf_candidates',lambda *_a,**_kw:candidates)
    got=[]
    monkeypatch.setattr(full,'download_pdf',lambda url,dest,headers=None: (got.append((url,headers)) or (False,'test')))
    full.try_download_candidate(c,tmp_path,email='',s2_key=None,core_key=None,elsevier_key='test-secret',elsevier_insttoken='test-inst',min_title_similarity=.5,priority_min_title_similarity=.5)
    assert got[0][1] is None and got[1][1]['X-ELS-APIKey']=='test-secret'

def test_query_credential_chain_not_forgotten(monkeypatch):
    m=MockWire(monkeypatch,[redirect('/b'),redirect('https://cdn.example.com/a')])
    with pytest.raises(net.NetworkPolicyError): net.get('https://example.com/a?api_key=secret')
    assert len(m.sockets)==2

def test_retry_after_excessive_no_wait(monkeypatch):
    m=MockWire(monkeypatch,[wire(b'secret','429 Too Many Requests',[('Retry-After','999999')])])
    monkeypatch.setattr(external.time,'sleep',lambda *_a: pytest.fail('espera não autorizada'))
    with pytest.raises(RuntimeError,match='retentativa cancelada'):
        external._request_text('https://example.com/a',http_retries=1,retryable_http_statuses=(429,))
    assert len(m.sockets)==1
