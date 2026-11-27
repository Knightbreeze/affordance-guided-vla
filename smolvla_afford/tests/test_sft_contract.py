import json
from pathlib import Path


def test_real_sft_pairs_and_execution_horizon():
    root = Path(__file__).resolve().parents[1] / 'configs'
    paths = sorted((root/'smolvla').glob('*.json'))
    assert len(paths) == 5
    for path in paths:
        baseline=json.loads(path.read_text())
        afford=json.loads((root/'smolvla_afford'/path.name).read_text())
        for config in [baseline,afford]:
            assert config['model']['chunk_size']==50
            assert config['training']['steps']==20000
            assert config['evaluation']['execution_horizon']==8
            assert config['data']['difficulty']=='clean'
            assert config['task']==path.stem
            assert '/'+config['task']+'/' in config['alignment']['teacher_cache_manifest']
            assert config['data']['training_root_v3'].endswith('/'+config['task'])
            assert config['training']['effective_batch_size']==64
        assert baseline['alignment']['coefficient']==0
        assert afford['alignment']['coefficient']==0.5
        for config in [baseline,afford]:
            for name in ['variant','output_root','run_identity']:config.pop(name)
            config['alignment'].pop('coefficient')
        assert baseline==afford
