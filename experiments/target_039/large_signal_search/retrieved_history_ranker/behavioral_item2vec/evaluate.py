"""Apply the frozen 0.10 residual and official fullFT200 scoring to both complete waves."""
import json
from ..id_residual_pilot import evaluate as metric
from . import data as ds


def main():
    receipt=json.loads((ds.HERE/'predictions.json').read_text())
    path=ds.WORK/'val.parquet'
    if ds.source.digest(path)!=receipt['sha256'] or ds.source.digest(ds.HERE/'protocol.md')!=receipt['protocol_sha256']:
        raise ValueError('Mismatch in registered protocol or prediction')
    assert metric.WEIGHT==.10
    result=metric.evaluate_file(path,ds.source.digest(ds.HERE/'predictions.json'))
    result['fit_sha256']=ds.source.digest(ds.HERE/'fit.json')
    result['protocol_sha256']=receipt['protocol_sha256']
    ds.source.atomic_json(ds.HERE/'results.json',result)
    for name,row in result['waves'].items():
        print(name,row['arms']['real'],row['real_vs_sham'],flush=True)


if __name__=='__main__':
    main()
