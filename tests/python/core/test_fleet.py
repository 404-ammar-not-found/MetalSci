import json
import pytest
from benchmarks.core.fleet import histories, regressions, report


def test_separate_histories(tmp_path):
    def sample(device, time, us, accepted=True):
        return dict(time=time, environment=dict(device=device, model='fixture', protocol='test'),
                    accepted=accepted, results={'example': dict(median_us=us, mad_us=1)})

    a, b = tmp_path/'first', tmp_path/'second'
    first = sample('A', '01', 100)
    second = sample('B', '02', 200)
    rejected = sample('A', '03', 300, False)
    a.write_text(json.dumps(first)+'\n'+json.dumps(second))
    b.write_text(json.dumps(rejected)+'\n'+json.dumps(first))
    records = histories([b, a])
    assert records == [first, second, rejected]
    groups = list(report(records))
    assert [g['baseline_us']['example'] for g in groups] == [100, 200]
    assert groups[0]['rejected'] == 1
    assert regressions(sample('A', '04', 130), records)
    assert not regressions(sample('B', '04', 130), records)
    assert not regressions(sample('C', '04', 130), records)
    b.write_text('{')
    with pytest.raises(ValueError, match='second:1'):
        histories([a, b])
