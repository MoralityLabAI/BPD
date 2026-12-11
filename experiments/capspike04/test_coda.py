import unittest
from coda import candidate_packet, compact_analytical, compile_ids, encode_ids, fresh_stream


def fixture_validator(program, p):
    # Local fixture only; integration uses gym_v2.parse_program_v2.
    if len(program['terms']) > 12 or any(t['op'] != 'freq' or t['rows'] or t['coeffs'] or not 0 <= t['value'] < p for t in program['terms']):
        raise ValueError('invalid fixture')


def fixture_table():
    return {'p': 5, 'families': {'a': [{'op':'freq', 'rows':[], 'coeffs':[], 'value':i,
        'sup_gap':.1, 'cal_gap':.2, 'cal_auc':.7} for i in range(3)]}}


def fixture_world(split, index, salt, query_start):
    def ex(i): return {'task': {'i': i}, 'mask': '1'}
    return {'root': salt, 'episode_id': 'ep', 'family': 'fixture', 'support':[ex(-1)],
            'calibration':[ex(-2)], 'query':[ex(i) for i in range(query_start, query_start+4)]}


class TestCoda(unittest.TestCase):
    def setUp(self):
        self.packet = candidate_packet(fixture_table(), fixture_validator)
        self.sha = self.packet['table_sha256']

    def test_roundtrip(self):
        s = [[0,8],[2,-3]]
        p = compile_ids(self.packet,s,self.sha,fixture_validator)
        self.assertEqual(encode_ids(self.packet,p,fixture_validator),s)
        self.assertEqual(compile_ids(self.packet,[],self.sha,fixture_validator),{'terms':[]})

    def test_invalid(self):
        for s in [[[0,0]],[[True,1]],[[0,9]],[[0,1],[0,-1]],[[3,1]],[[0,1.0]],{'x':1}]:
            with self.assertRaises(ValueError): compile_ids(self.packet,s,self.sha,fixture_validator)
        with self.assertRaises(ValueError): compile_ids(self.packet,[], 'wrong',fixture_validator)
        self.packet['candidates'][0]['feature']['value']=4
        with self.assertRaises(ValueError): compile_ids(self.packet,[],self.sha,fixture_validator)

    def test_compact(self):
        p = compile_ids(self.packet,[[0,8],[2,-3]],self.sha,fixture_validator)
        self.assertEqual(compact_analytical(p,5,fixture_validator,width=1),{'terms':[p['terms'][0]]})
        q = compact_analytical(p,5,fixture_validator,qmax=4)
        self.assertEqual([t['weight'] for t in q['terms']],[4,-2])

    def test_missing_id(self):
        p={'terms':[{'op':'freq','rows':[],'coeffs':[],'value':4,'weight':1}]}
        with self.assertRaises(ValueError): encode_ids(self.packet,p,fixture_validator)

    def test_stream(self):
        e=fresh_stream(fixture_world,'dev',0,'salt',5)
        self.assertEqual(len({x['task']['i'] for w in e for x in w['query']}),20)
        with self.assertRaises(ValueError): fresh_stream(fixture_world,'confirmation',0,'salt')
        def bad(split,index,salt,query_start): return fixture_world(split,index,salt,0)
        with self.assertRaises(ValueError): fresh_stream(bad,'dev',0,'salt')


if __name__ == '__main__': unittest.main()
