import sys,importlib.util
spec=importlib.util.spec_from_file_location('s',(str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/scripts/_golfw_score.py'))
s=importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
ROOT=str(__import__('pathlib').Path(__file__).resolve().parents[1])
N=int(sys.argv[1]); path=sys.argv[2]
try:
    w=s.verify(path,N)
except Exception as e:
    print("VERIFY ERR",repr(e)); raise
mem,params=s.score(path,N)
cost=None if mem is None else mem+params
print(f'task{N}: wrong={w} mem={mem} params={params} cost={cost}')
