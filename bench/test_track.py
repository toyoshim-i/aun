"""Exercise history comparison and regression failures without compiling Z80 code."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('track', Path(__file__).with_name('track.py'))
track = importlib.util.module_from_spec(spec)
spec.loader.exec_module(track)

class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)/'base.json'
        self.out = Path(self.temp.name)/'out.json'
        self.csv = ('case,variant,input,code_bytes,ram_bytes,stack_bytes,tstates,result\n'
                    'kernel,plain,0,100,20,4,1000,7\n'
                    'mdxnt,aun,fm_ssg,5000,481,30,90749,123\n'
                    'mdxnt,asm_reference,fm_ssg,4028,439,,91899,123\n')

    def invoke(self, *extra):
        def run(args, **kwargs):
            Path(kwargs['env']['AUN_BENCH_CSV']).write_text(self.csv)
        argv = ['track.py','--baseline',str(self.base),'--output',str(self.out),*extra]
        with patch('sys.argv',argv), patch.object(track.subprocess,'run',side_effect=run), \
             patch.object(track,'command',return_value='test'), \
             patch.object(track,'tool_version',return_value='test'), \
             patch.object(track,'compiler_fingerprint',return_value='test'), \
             contextlib.redirect_stdout(io.StringIO()):
            track.main()

    def test_roundtrip_and_nullable_stack(self):
        self.invoke('--write-baseline')
        self.invoke('--max-regression','0')
        result=json.loads(self.out.read_text())
        self.assertIsNone(result['rows'][-1]['stack_bytes'])
        self.assertEqual(len(result['rows']),3)

    def test_regression_fails_and_keeps_baseline(self):
        self.invoke('--write-baseline')
        original=self.base.read_bytes()
        self.csv=self.csv.replace('4,1000,7','4,1001,7')
        with self.assertRaisesRegex(SystemExit,'Regression threshold'):
            self.invoke('--max-regression','0','--write-baseline')
        self.assertEqual(self.base.read_bytes(),original)
        self.assertTrue(self.out.exists())

    def test_changed_definition_requires_explicit_reset(self):
        self.invoke('--write-baseline')
        data=json.loads(self.base.read_text());data['workload_sha256']='different'
        self.base.write_text(json.dumps(data))
        with self.assertRaisesRegex(SystemExit,'definition changed'):
            self.invoke()
        self.invoke('--write-baseline')

    def test_changed_output_is_rejected(self):
        self.invoke('--write-baseline')
        self.csv=self.csv.replace('4,1000,7','4,1000,8')
        with self.assertRaisesRegex(SystemExit,'Output mismatch'):
            self.invoke()

if __name__ == '__main__':
    unittest.main()
