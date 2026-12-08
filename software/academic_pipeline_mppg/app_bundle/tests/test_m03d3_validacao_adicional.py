"""Recusa de metadados e marcadores bibliográficos produzidos pelo modelo."""
import pytest
from academic_pipeline.scientific_writing import validate_section

@pytest.mark.parametrize('text', ['', '   ', 'Silva (2020)', 'Ver [12]', '@desconhecido', '{{desconhecido}}'])
def test_resposta_invalida_nao_publicada(text):
    spec = {'id': 's', 'titulo': 'Seção', 'evidencias': ['e1']}
    with pytest.raises(ValueError):
        validate_section({'paragrafos': [{'texto': text, 'evidencias': ['e1']}]}, spec, {'e1': {'fonte': 'f1'}})
