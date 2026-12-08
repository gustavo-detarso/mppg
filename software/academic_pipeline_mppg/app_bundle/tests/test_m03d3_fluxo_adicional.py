"""Validações adicionais do contrato de redação estruturada."""
import pytest
from academic_pipeline.scientific_writing import validate_section


def test_resposta_exige_ids_de_evidencia_da_secao():
    spec = {'id': 's', 'titulo': 'Seção', 'evidencias': ['e1']}
    evidence = {'e1': {'fonte': 'fonte1'}, 'e2': {'fonte': 'fonte2'}}
    for ids in ([], ['e2'], ['e1', 'e1'], ['desconhecida']):
        with pytest.raises(ValueError):
            validate_section({'paragrafos': [{'texto': 'Conteúdo.', 'evidencias': ids}]}, spec, evidence)
    with pytest.raises(ValueError):
        validate_section({'paragrafos': [{'texto': 'Conteúdo.', 'evidencias': ['e1'], 'autor': 'Inventado'}]}, spec, evidence)
