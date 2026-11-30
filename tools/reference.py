"""Load a reference module with repository imports available. No training job submitted."""
import argparse,runpy,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('script');p.add_argument('args',nargs=argparse.REMAINDER);a=p.parse_args()
 path=(ROOT/'research'/a.script).resolve()
 if not path.is_relative_to(ROOT/'research') or path.suffix!='.py':p.error('Choose a research Python file')
 sys.path.insert(0,str(ROOT));sys.path.insert(0,str(path.parent));sys.argv=[str(path)]+a.args;runpy.run_path(str(path),run_name='__main__')
if __name__=='__main__':main()
