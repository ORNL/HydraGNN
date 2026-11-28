"""Tests for relocated code, data layouts and manifest-bound provenance."""
import hashlib,importlib.util,json,os,shutil,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]

class ReleasePaths(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.base=Path(self.temp.name).resolve()
        self.code=self.base/'revision_R2'/'renamed code';self.code.mkdir(parents=True)
        self.data=self.base/'renamed data';self.data.mkdir()
        source=ROOT/'fip_release_paths.py'
        shutil.copyfile(source,self.code/'fip_release_paths.py')
        spec=importlib.util.spec_from_file_location('isolated_paths',self.code/'fip_release_paths.py')
        self.r=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.r)
        env={k:v for k,v in os.environ.items() if not k.startswith('FIP_')}
        env['FIP_DATA_ROOT']=str(self.data)
        self.env=patch.dict(os.environ,env,clear=True);self.env.start();self.addCleanup(self.env.stop)
        self.graph='examples/cpfem_fip_data/outputs/full_data_v5.pt'

    def layout(self,mapping):
        p=self.base/'layout.json';p.write_text(json.dumps(mapping));os.environ['FIP_DATA_LAYOUT']=str(p)

    def test_code_root_independent_of_cwd(self):
        self.assertEqual(self.r.code_root(),self.code)
        self.assertEqual(self.r.code_path('examples/run.py'),self.code/'examples/run.py')
        self.assertEqual(self.r.data_path(self.graph),self.data/self.graph)

    def test_assembled_default(self):
        del os.environ['FIP_DATA_ROOT']
        self.assertEqual(self.r.data_root(),self.code)
        os.environ['FIP_RELEASE_ROOT']=str(self.data)
        self.assertEqual(self.r.data_root(),self.data)

    def test_exact_prefix_and_idempotence(self):
        self.layout({'examples':'inputs','examples/cpfem_fip_data/outputs':'graphs',self.graph:'raw/steel.pt'})
        target=self.data/'raw/steel.pt'
        for value in (self.graph,'/old/source/'+self.graph,'C:\\old\\source\\'+self.graph.replace('/','\\'),self.code/self.graph,self.data/self.graph,target):
            self.assertEqual(self.r.rebase_path(value),target)
        self.assertEqual(self.r.data_path('examples/foo.bin'),self.data/'inputs/foo.bin')
        self.assertEqual(self.r.data_path('examples2/foo.bin'),self.data/'examples2/foo.bin')

    def test_parent_named_like_logical_prefix(self):
        key='revision_R2/studies/demo/results.json'
        self.assertEqual(self.r.rebase_path('/old/revision_R2/working/snapshot/'+key),self.data/key)

    def test_invalid_mappings_and_escape(self):
        for mapping in ({'examples':'../escape'},{'examples':'C:/absolute'},{'examples':'/absolute'},{'examples/':'x','examples':'y'}):
            self.layout(mapping)
            with self.assertRaises(ValueError):self.r.data_path(self.graph)
        del os.environ['FIP_DATA_LAYOUT']
        for name in ('../outside','/absolute','C:/absolute'):
            with self.assertRaises(ValueError):self.r.code_path(name)

    def test_data_hash_alias_and_tamper(self):
        self.layout({self.graph:'renamed/steel.pt'})
        target=self.r.data_path(self.graph);target.parent.mkdir();target.write_bytes(b'public bytes')
        old=hashlib.sha256(b'old metadata').hexdigest();new=hashlib.sha256(target.read_bytes()).hexdigest()
        manifest=self.base/'external manifest.json'
        manifest.write_text(json.dumps([dict(archive='FIP_steel_graphs.zip',path=self.graph,sha256=new,original_sha256=old)]))
        os.environ['FIP_DATA_MANIFEST']=str(manifest)
        self.assertTrue(self.r.matches_published_hash(self.graph,old))
        self.assertTrue(self.r.matches_published_hash(target,new))
        self.assertFalse(self.r.matches_published_hash(target,'unrelated'))
        target.write_bytes(b'changed bytes')
        self.assertFalse(self.r.matches_published_hash(target,old))

    def test_code_hash_alias_and_tamper(self):
        target=self.code/'example.py';target.write_bytes(b'public source')
        old=hashlib.sha256(b'old source').hexdigest();new=hashlib.sha256(target.read_bytes()).hexdigest()
        (self.code/'FIP_CODE_MANIFEST.json').write_text(json.dumps({'files':{'example.py':dict(sha256=new,original_source_sha256=old)}}))
        self.assertTrue(self.r.matches_published_hash(target,old))
        target.write_bytes(b'changed source');self.assertFalse(self.r.matches_published_hash(target,old))

    def test_fingerprint_ambiguity(self):
        self.assertEqual(self.r.stored_fingerprint({self.graph:'abc'},self.r.data_path(self.graph)),'abc')
        with self.assertRaises(KeyError):
            self.r.stored_fingerprint({self.graph:'abc','/old/'+self.graph:'abc'},self.r.data_path(self.graph))

if __name__=='__main__':unittest.main()
