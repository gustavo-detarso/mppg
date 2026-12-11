"""Entrypoint oficial do Academic Pipeline."""

from __future__ import annotations

from collections.abc import Sequence

from .runtime import run


def main(argv: Sequence[str] | None = None) -> int:
    """Executa o runtime oficial por rotas canônicas nativas."""

    # MPPG_MINUTA_CLI_INTEGRATION_V1
    from sys import argv as _minuta_sys_argv
    _minuta_argv = _minuta_sys_argv[1:] if argv is None else list(argv)
    if _minuta_argv[:2] == ['cientifico', 'bibliografia-r13']:
        from .r13_bibliographic_interface import main as bibliographic_main
        return bibliographic_main(_minuta_argv[2:])
    if _minuta_argv[:2] == ['cientifico', 'r13']:
        from .r13_runtime import main as r13_main
        return r13_main(_minuta_argv[2:])
    if _minuta_argv[:2] == ['cientifico', 'fechamento']:
        from .scientific_closure_cli import main as closure_main
        return closure_main(_minuta_argv[2:])
    if _minuta_argv[:2] == ['cientifico', 'reconciliar-prisma']:
        from .scientific_prisma_cli import main as prisma_main
        return prisma_main(_minuta_argv[2:])
    if _minuta_argv[:2] == ['cientifico', 'pesquisa']:
        from .scientific_search_cli import main as search_main
        return search_main(_minuta_argv[2:])
    if _minuta_argv and _minuta_argv[0] == 'cientifico':
        from .scientific_workflow import main as scientific_main
        return scientific_main(_minuta_argv[1:])
    if _minuta_argv and _minuta_argv[0] == 'minuta':
        from .minuta_runtime import main as _minuta_main
        return _minuta_main(_minuta_argv[1:])
    # MPPG_MINUTA_TUI_V25
    if '--tui' in _minuta_argv:
        from .minuta_tui import run_with_minuta_menu as _minuta_tui_wrap
        return _minuta_tui_wrap(lambda: run(argv))
    return run(argv)
