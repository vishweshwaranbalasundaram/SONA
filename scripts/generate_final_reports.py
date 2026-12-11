import json
import sys
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

from sona.config import SimulationConfig
from sona.system import WirelessIntelligenceSystem

out=ROOT/'outputs'/'final_system'
out.mkdir(parents=True,exist_ok=True)
rows=[]
for snr in range(-2,27,2):
    for policy in ('AI_ADAPTIVE','BPSK','QPSK','16QAM'):
        config=SimulationConfig(snr_db=float(snr),channel_seed=2026,payload_bits=2048,
                                num_packets=20,modulation=policy,allow_out_of_domain=True)
        summary,packets=WirelessIntelligenceSystem(config).run_batch()
        rows.append({'snr_db_esn0':snr,'policy':policy,**summary})
frame=pd.DataFrame(rows)
frame.to_csv(out/'simulation_results.csv',index=False)
(out/'evaluation_summary.json').write_text(json.dumps({
    'status':'generated','model':'outputs/experiment25_reliability_controller.joblib',
    'packet_count_per_snr_policy':20,'snr_sweep_db':list(range(-2,27,2)),
    'policies':['AI_ADAPTIVE','BPSK','QPSK','16QAM'],
    'synthetic_data':True,'domain_db_esn0':'[-2,26]',
},indent=2),encoding='utf-8')
print(out/'simulation_results.csv')
