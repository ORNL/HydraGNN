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
        layout = Path('examples/fip/reproducibility/archive_paths.json')
        (self.code/layout).parent.mkdir(parents=True)
        shutil.copyfile(ROOT/layout,self.code/layout)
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

    def test_archived_code_path_alias(self):
        old='examples/fip_revision_restart_20261005/final_repeated_evaluation/gnn/runner.py'
        new='examples/fip/models/adaptive_repeated/runner.py'
        target=self.code/new;target.parent.mkdir(parents=True);target.write_bytes(b'current code')
        expected=hashlib.sha256(b'archived code').hexdigest()
        entry=dict(sha256=hashlib.sha256(target.read_bytes()).hexdigest(),source_sha256_aliases=[expected])
        (self.code/'FIP_CODE_MANIFEST.json').write_text(json.dumps({'files':{new:entry}}))
        for key in (old,'/old/source/'+old,'C:/old/source/'+old,self.code/old,target):
            self.assertEqual(self.r.rebase_path(key),target)
            self.assertTrue(self.r.matches_published_hash(key,expected))
        self.assertEqual(self.r.stored_fingerprint({old:expected},target),expected)
        target.write_bytes(b'tampered');self.assertFalse(self.r.matches_published_hash(old,expected))

    def test_data_not_moved_by_code_alias(self):
        key='examples/fip_revision_restart_20261005/controlled_gnn/results/checkpoint.pt'
        record=dict(archive='FIP_models_and_partitions.zip',path=key,sha256='unused')
        manifest=self.data/'FILE_MANIFEST.json';manifest.write_text(json.dumps([record]))
        self.assertEqual(self.r.rebase_path(key),self.data/key)

if __name__=='__main__':unittest.main()
