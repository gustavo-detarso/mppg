import json
import traceback
from urllib.error import HTTPError, URLError

import pytest

from app_bundle.scripts.pipeline import prisma_busca_externa as search
from app_bundle.scripts.pipeline import safe_bibliographic_http as http


def test_http_diagnostico_sem_credenciais(monkeypatch):
    secret = 'segredo@example.invalid'
    def fail(*args, **kwargs):
        raise URLError('https://example.org/?email=' + secret)
    monkeypatch.setattr(http, 'get', fail)
    with pytest.raises(search.BibliographicRequestError) as caught:
        search._request_json('https://example.org/?email=' + secret)
    assert caught.value.category == 'network'
    assert secret not in ''.join(traceback.format_exception(caught.value))


def test_http_distingue_falhas(monkeypatch):
    cases = [(HTTPError('https://example.org/?token=secret', 429, 'secret', {}, None), 'http', '429'),
             (URLError('secret'), 'network', 'rede'),
             (http.NetworkPolicyError('secret'), 'policy', 'segurança'),
             (TimeoutError('secret'), 'network', 'esgotado')]
    for error, category, message in cases:
        def fail(*args, **kwargs):
            raise error
        monkeypatch.setattr(http, 'get', fail)
        with pytest.raises(search.BibliographicRequestError) as caught:
            search._request_json('https://example.org/?token=secret')
        assert caught.value.category == category
        assert message in str(caught.value)
        assert 'secret' not in str(caught.value)
    monkeypatch.setattr(http, 'get', lambda *a, **k: (b'{"secret":', {}, ''))
    with pytest.raises(search.BibliographicRequestError) as caught:
        search._request_json('https://example.org/')
    assert caught.value.category == 'invalid_json'
    assert 'secret' not in ''.join(traceback.format_exception(caught.value))


def test_unpaywall_contabiliza_resultados_mistos(monkeypatch):
    monkeypatch.setenv('UNPAYWALL_EMAIL', 'secret@example.invalid')
    monkeypatch.setattr(search.time, 'sleep', lambda _: None)
    outcomes = iter([b'{"best_oa_location":{"url_for_pdf":"https://example.org/a.pdf"}}',
                     b'{"oa_locations":[]}', b'bad secret', URLError('secret'), b'[]'])
    def get(*args, **kwargs):
        value = next(outcomes)
        if isinstance(value, Exception):
            raise value
        return value, {}, ''
    monkeypatch.setattr(http, 'get', get)
    records = [{'id_registro': f'p:{i}', 'doi': f'10.1234/{i}'} for i in range(5)]
    result = search._enrich_with_unpaywall(records, {'enrich_unpaywall': True, 'unpaywall_limit': 5})
    assert (result['checked'], result['succeeded'], result['enriched'], result['no_location'], result['invalid'], result['errors']) == (5, 2, 1, 1, 2, 1)
    assert [x['status'] for x in result['results']] == ['enriched', 'no_location', 'invalid', 'error', 'invalid']
    assert records[0]['url_pdf_aberto'] == 'https://example.org/a.pdf'
    assert 'secret' not in json.dumps(result)
    assert result['results'][0]['doi'] == '10.1234/0'


def test_unpaywall_erro_nao_equivale_sem_acesso(monkeypatch):
    monkeypatch.setenv('UNPAYWALL_EMAIL', 'secret@example.invalid')
    monkeypatch.setattr(search.time, 'sleep', lambda _: None)
    def fail(*args, **kwargs):
        raise URLError('secret')
    monkeypatch.setattr(http, 'get', fail)
    record = {'id_registro': 'x:1', 'doi': '10.1234/test'}
    result = search._enrich_with_unpaywall([record], {'enrich_unpaywall': True, 'unpaywall_limit': 1})
    assert result['errors'] == 1 and result['no_location'] == 0 and result['succeeded'] == 0
    assert 'url_pdf_aberto' not in record


def test_unpaywall_preserva_limite_e_contrato(monkeypatch):
    monkeypatch.setenv('UNPAYWALL_EMAIL', 'secret@example.invalid')
    monkeypatch.setattr(search.time, 'sleep', lambda _: None)
    calls = []
    def get(url, **kwargs):
        calls.append(url)
        return b'{}', {}, ''
    monkeypatch.setattr(http, 'get', get)
    records = [{'doi': '10.1234/a'}, {'doi': '10.1234/b'}, {'doi': '10.1234/c', 'url_pdf_aberto': 'existing'}]
    result = search._enrich_with_unpaywall(records, {'enrich_unpaywall': True, 'unpaywall_limit': 1})
    assert len(calls) == 1 and result['checked'] == 1 and result['enriched'] == 0
    assert result['enabled'] is True and result['reason'] == ''
    assert result['no_location'] == 1
    disabled = search._enrich_with_unpaywall(records, {'enrich_unpaywall': False})
    assert (disabled['enabled'], disabled['checked'], disabled['enriched'], disabled['reason']) == (False, 0, 0, 'desativado')
    monkeypatch.delenv('UNPAYWALL_EMAIL')
    missing = search._enrich_with_unpaywall(records, {'enrich_unpaywall': True})
    assert missing['checked'] == 0 and missing['reason'] == 'UNPAYWALL_EMAIL ausente'


def test_core_diagnostico_final_preserva_falha_recuperacao(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('CORE_API_KEY', 'token-ficticio-secreto')
    monkeypatch.setattr(search.time, 'sleep', lambda _: None)
    calls = []
    def fail(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise URLError('token-ficticio-secreto')
        raise HTTPError(url + '&token=token-ficticio-secreto', 403, 'segredo', {}, None)
    monkeypatch.setattr(http, 'get', fail)
    cfg = {'busca_prisma': {'bases': ['core'], 'consulta_geral': 'tema',
                            'limite_por_base': 20, 'core_max_retries': 0,
                            'core_degraded_max_retries': 0}}
    with pytest.raises(RuntimeError) as caught:
        search.run_external_prisma_search(cfg, tmp_path / 'out', 'teste')
    diagnostic = str(caught.value)
    assert len(calls) == 2
    assert 'HTTP 403' in diagnostic and 'recuperação' in diagnostic
    assert 'token-ficticio-secreto' not in diagnostic and 'https://' not in diagnostic


def test_unpaywall_campos_localizacao_invalidos(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('UNPAYWALL_EMAIL', 'ficticio@example.invalid')
    monkeypatch.setattr(search.time, 'sleep', lambda _: None)
    payloads = iter([{'best_oa_location': {'url_for_pdf': 42}},
                     {'best_oa_location': {'url': 'texto arbitrario'}},
                     {'oa_locations': [{'url': 'https://example.org/ok'}, {'url_for_pdf': []}]},
                     {'best_oa_location': {'url': None, 'url_for_pdf': ''}},
                     {'oa_locations': [{'url': 'https://example.org/ok'}]}])
    monkeypatch.setattr(http, 'get', lambda *a, **k: (json.dumps(next(payloads)).encode(), {}, ''))
    records = [{'id_registro': str(i), 'doi': f'10.1234/{i}'} for i in range(5)]
    result = search._enrich_with_unpaywall(records, {'enrich_unpaywall': True, 'unpaywall_limit': 5})
    assert [entry['status'] for entry in result['results']] == ['invalid', 'invalid', 'invalid', 'no_location', 'enriched']
    assert (result['checked'], result['succeeded'], result['invalid'], result['no_location'], result['enriched']) == (5, 2, 3, 1, 1)
    assert all('url_pdf_aberto' not in record for record in records[:4])


@pytest.mark.parametrize('status', [403, 503])
def test_scielo_bloqueio_preserva_http_no_diagnostico(monkeypatch, tmp_path, status):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('SCIELO_API_TOKEN', 'token-ficticio-secreto')
    monkeypatch.setattr(search.time, 'sleep', lambda _: None)
    calls = []
    def fail(url, **kwargs):
        calls.append(url)
        raise HTTPError(url + '&token=token-ficticio-secreto', status, 'Bunny Shield', {}, None)
    monkeypatch.setattr(http, 'get', fail)
    cfg = {'busca_prisma': {'bases': ['scielo'], 'consulta_geral': 'tema', 'limite_por_base': 20}}
    with pytest.raises(RuntimeError) as caught:
        search.run_external_prisma_search(cfg, tmp_path / 'out', 'teste')
    diagnostic = ''.join(traceback.format_exception(caught.value))
    assert len(calls) == 1
    assert f'HTTP {status}' in diagnostic and 'Bunny Shield' in diagnostic
    assert 'token-ficticio-secreto' not in diagnostic and 'https://' not in diagnostic


def test_core_recuperacao_preserva_tipo_politica(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('CORE_API_KEY', 'token-ficticio-secreto')
    monkeypatch.setattr(search.time, 'sleep', lambda _: None)
    calls = []
    def fail(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise URLError('token-ficticio-secreto')
        raise http.NetworkPolicyError('token-ficticio-secreto')
    monkeypatch.setattr(http, 'get', fail)
    config = {'per_base': 20, 'year_start': None, 'year_end': None,
              'provider_retry_settings': {'core': {'max_retries': 0}}}
    with pytest.raises(http.NetworkPolicyError) as caught:
        search._core('tema', config)
    assert len(calls) == 2
    assert isinstance(caught.value, search.BibliographicRequestError)
    assert caught.value.category == 'policy' and 'recuperação' in str(caught.value)
    assert 'token-ficticio-secreto' not in ''.join(traceback.format_exception(caught.value))
