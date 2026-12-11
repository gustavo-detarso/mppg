"""Bridge offline sem teto global artificial. Política financeira continua soberana."""
from math import inf
from .ponte_e3b6 import ScopeBridge
from .revisao_semantica import require

class ProgressBridge(ScopeBridge):
    def __init__(self,mod,client,ledger,log,*,transport,session_limit=None):
        require(transport=='TRANSPORTE_SIMULADO','F.3A não autoriza transporte real')
        require(session_limit is None or type(session_limit) is int and session_limit>0,'Quota de sessão inválida')
        super().__init__(mod,client,ledger,log,transport=transport,limit=20)
        self.limit=session_limit
    def remaining(self):
        s=self.ledger.status(); p=s['politica']
        if s['pendentes'] or s['reservas_excedidas'] or s['tokens_restantes']==0 or s['micro_usd_restantes']==0: return 0
        local=inf if self.limit is None else max(0,self.limit-self.used)
        global_=inf if p['limite_chamadas'] is None else max(0,p['limite_chamadas']-s['chamadas'])
        return min(local,global_)
