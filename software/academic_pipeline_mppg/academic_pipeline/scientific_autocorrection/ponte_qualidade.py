"""R13-E.3: compatibilidade com limites globais opcionais; quota do piloto separada."""
from .ponte_ia import Bridge

class QualityBridge(Bridge):
    def remaining(self):
        s=self.ledger.status(); p=s['politica']
        if s['pendentes'] or s['reservas_excedidas']: return 0
        if s['tokens_restantes']==0 or s['micro_usd_restantes']==0: return 0
        local=max(0,self.limit-self.used)
        return local if p['limite_chamadas'] is None else max(0,min(local,p['limite_chamadas']-s['chamadas']))
