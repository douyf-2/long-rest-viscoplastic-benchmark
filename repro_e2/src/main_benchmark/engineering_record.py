"""Append-only A8 execution records, including hashes and failed exit status."""
from .g3_common import ROOT, utc, sha_file
import argparse
import json
import subprocess
import sys


def hashes():
    return {p.name: sha_file(p) for p in sorted((ROOT/'main_benchmark').glob('*.py'))}


def log(message, code=None):
    with (ROOT/'main_benchmark/TEST_LOG.md').open('a', encoding='utf-8', newline='\n') as f:
        f.write('\n- '+utc()+' '+message+'\n')
        if code is not None:
            f.write('  - 代码 SHA256：`'+json.dumps(code, sort_keys=True)+'`\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    records = ROOT/'main_benchmark/engineering_records'
    records.mkdir(exist_ok=True)
    stamp = utc().replace(':','').replace('-','').replace('+','_').replace('.','_')
    output = records/(stamp+'_'+args.label+'.out')
    code = hashes()
    log('开始工程核验 '+args.label+'；命令 `'+subprocess.list2cmdline(command)+
        '`；输出 `'+str(output.relative_to(ROOT))+'`。', code)
    try:
        with output.open('x', encoding='utf-8', newline='\n') as f:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding='utf-8', errors='replace')
            for line in process.stdout:
                f.write(line)
                f.flush()
                print(line, end='', flush=True)
            status = process.wait()
        log('结束工程核验 '+args.label+'；退出码 '+str(status)+'；输出 SHA256 `'+sha_file(output)+
            '`；失败记录保留。')
    except BaseException as exc:
        log('工程核验 '+args.label+' 异常 '+repr(exc)+'；记录保留。')
        raise
    raise SystemExit(status)


if __name__ == '__main__':
    main()
