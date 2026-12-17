"""Regression checks for real-upload reports independent of GPU files."""
import copy

from fastapi.testclient import TestClient
from backend import contact_review as review
from backend.server import create_app
from backend.test_server import analyze, upload, wait_for


def test_correct_add_and_undo_on_the_original_timeline(tmp_path):
    def media(*args):
        raw = analyze(*args)
        raw.update(positions=[None]*107, events=[dict(id='a', kind='hit', side='far', stroke='forehand',
                                                    time_s=0., frame=0)])
        return raw

    with TestClient(create_app(tmp_path, media)) as client:
        job = '/api/jobs/'+upload(client).json()['id']
        info = wait_for(client, job)
        url = job+'/edits'
        added = dict(id='manual-5', frame=5, kind='hit', side='near', stroke='serve')
        changed = dict(id='a', kind='hit', side='far', stroke='backhand')
        for invalid in ([added, added], [dict(added, frame=107, id='manual-107')],
                        [dict(added, id='manual-4')], [dict(changed, stroke='anything')],
                        [dict(added, kind='bounce')], [dict(changed, side=None)]):
            assert client.put(url, json={'edits': invalid}).status_code == 422
        patches = [changed, added]
        saved = client.put(url, json={'edits':patches,'expectedRevision':info['revision']})
        assert saved.is_success
        result = client.get(job+'/result').json()
        assert result['edits']==patches and result['events'][0]['stroke']=='forehand'
        assert client.put(url, json={'edits': [], 'expectedRevision': info['revision']}).status_code==409
        assert client.put(url, json={'edits': []}).is_success
        assert not client.get(job+'/result').json()['edits']


def test_opposite_orientation_same_contact_and_unclassified_overhead():
    box = [200,100,25,50,.2,.1]
    r = {'calibration':'auto','_tracks':[{'near':box,'far':box}]}
    for side, expected in [('near','forehand'), ('far','backhand')]:
        e = dict(side=side, frame=0, image_xy=[220,95])
        review._classify(r,e)
        assert e['stroke']==expected and e['hit_uv']==[.2,.1]
    for point in ([201,99],[206,66]):
        e = dict(side='far', frame=0, image_xy=point)
        review._classify(r,e)
        assert 'stroke' not in e
    r['calibration']='estimated'
    e=dict(side='far', frame=0, image_xy=[201,67], stroke='serve')
    review._classify(r,e)
    assert e['stroke']=='serve' and 'hit_uv' not in e


def test_hidden_return_requires_support_and_must_not_span_a_cut():
    p = [[120,100-5*abs(i-9)] if abs(i-9)>3 else None for i in range(19)]
    r = {'positions':p, 'fps':30,'_tracks':[{'near':[124,108,26,50,.2,.7]}]*19}
    frames = [[] for _ in p]
    pose = dict(frames=frames, width=640, height=360)
    events = []
    review._gap_events(r,pose,events,0,len(p))
    assert not events
    frames[6]=[{'points':[[120,93],[120,107],[130,100],[115,100],[125,100]]}]
    review._gap_events(r,pose,events,0,9)
    review._gap_events(r,pose,events,9,len(p))
    assert not events
    original=copy.deepcopy(r)
    review._gap_events(r,pose,events,0,len(p))
    assert len(events)==1 and events[0]['frame']==9 and events[0]['estimated']
    review._gap_events(r,pose,events,0,len(p))
    assert len(events)==1 and r==original


def test_health_for_persistent_training_records(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        status=client.get('/api/health').json()
        assert status['vision']=='contact-review-mix' and status['reportVersion']==3
