"""Check historical-study routing without running a scientific study."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('study_dispatch', HERE / 'run.py')
dispatch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dispatch)


class StudyDispatch(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.workspace = self.base / 'assembled snapshot'
        self.workspace.mkdir()
        layout = json.loads((HERE / 'reproducibility/archive_paths.json').read_text())
        self.launcher = next(old for old,new in layout['files'].items() if new == 'examples/fip/run.py')
        self.archive = self.base / 'code.zip'
        self.payload = {self.launcher: b'print("example")\n', 'module.py': b'VALUE=1\n'}
        with zipfile.ZipFile(self.archive,'w') as z:
            for name,content in self.payload.items():
                z.writestr(name,content)
                p=self.workspace/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(content)
        self.anchor=patch.object(dispatch,'FROZEN_CODE_SHA256',hashlib.sha256(self.archive.read_bytes()).hexdigest())
        self.anchor.start();self.addCleanup(self.anchor.stop)

    def test_all_registered_sources_exist(self):
        registry=json.loads((HERE/'reproducibility/studies.json').read_text())
        self.assertEqual(len(registry),17)
        for name in registry.values():self.assertTrue(dispatch.code_path(name).is_file(),name)

    def test_verified_workspace(self):
        self.assertEqual(dispatch.verify_workspace(self.workspace,self.archive),self.workspace.resolve())

    def test_modified_dependency_rejected(self):
        (self.workspace/'module.py').write_bytes(b'VALUE=2\n')
        with self.assertRaisesRegex(ValueError,'Archived source differs'):
            dispatch.verify_workspace(self.workspace,self.archive)

    def test_changed_archive_rejected(self):
        self.archive.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'does not match'):
            dispatch.verify_workspace(self.workspace,self.archive)

    def test_launcher_must_be_verified_member(self):
        with self.assertRaisesRegex(ValueError,'launcher is not part'):
            dispatch.verify_workspace(self.workspace,self.archive,required_member='other.py')

    def test_argument_and_environment_isolation(self):
        args=['run.py','replay','--archive-workspace',str(self.workspace),'--archive-code',str(self.archive),'--','--help']
        with patch.object(sys,'argv',args),patch.dict(os.environ,{'FIP_DATA_ROOT':'wrong','PYTHONPATH':'wrong'}),patch.object(dispatch.subprocess,'run') as launch:
            dispatch.main()
        positional,kw=launch.call_args
        self.assertEqual(positional[0],[sys.executable,str(self.workspace.resolve()/self.launcher),'replay','--','--help'])
        self.assertEqual(kw['cwd'],self.workspace.resolve())
        self.assertNotIn('FIP_DATA_ROOT',kw['env'])
        self.assertNotIn('PYTHONPATH',kw['env'])
        self.assertTrue(kw['check'])


if __name__=='__main__':unittest.main()
