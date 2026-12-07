"""Extract only pinned UNSW raw49 source CSVs from the verified archive."""
from pathlib import Path
import argparse,hashlib,json,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1]
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,default=ROOT/'data/archives/UNSW-NB15.zip');p.add_argument('--output',type=Path,default=ROOT/'data/raw/unsw');args=p.parse_args()
 manifest=json.loads((ROOT/'data/download_manifest.json').read_text());item=next(v for v in manifest['files'] if v['dataset']=='unsw')
 if sha(args.archive)!=item['sha256']:raise ValueError('Archive SHA256 does not match the pinned source')
 sources=json.loads((ROOT/'data/metadata/raw_sources.json').read_text())['unsw'];args.output.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(args.archive) as z:
  for source in sources:
   names=[v for v in z.namelist() if Path(v).name==source['filename']]
   if len(names)!=1:raise ValueError('Ambiguous/missing raw source in archive')
   target=args.output/source['filename']
   with z.open(names[0]) as src,target.open('wb') as dst:shutil.copyfileobj(src,dst)
   if sha(target)!=source['sha256']:raise ValueError('Extracted raw source digest changed')
   print('Verified',target.name)
if __name__=='__main__':main()
