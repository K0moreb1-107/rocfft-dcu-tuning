"""Install the selected EXP131 butterfly formulas and apply rocFFT formatting."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import textwrap

ROOT=Path('/public/home/zhangkewei/zr')
EXP=ROOT/'experiments/EXP-131'
SRC=ROOT/'rocm-libraries-rocm-7.2.2/projects/rocfft/library/src'
REC=EXP/'records/implementation-20261101'


def tokens(text):
    text=re.sub(r'/\*.*?\*/|//[^\n]*','',text,flags=re.S)
    return re.sub(r'\s+','',text)


def format_straight_line(text,radix):
    # Match the surrounding four-space, aligned-assignment rocFFT style.
    # These unrolled bodies contain declarations and assignments only.
    if radix in [11,13,17]:
        lines=[]
        in_body=False
        for raw in text.splitlines():
            stripped=raw.strip()
            if stripped=='{':
                in_body=True
                lines.append('{')
            elif stripped=='}':
                in_body=False
                lines.append('}')
            elif in_body and not stripped.startswith('//'):
                for statement in stripped.split(';'):
                    if not statement.strip():continue
                    statement=statement.strip()+';'
                    statement=re.sub(r'\s*(\+=|=)\s*',r' \1 ',statement)
                    statement=re.sub(r'\s*,\s*',', ',statement)
                    statement=re.sub(r'(?<!\+)\+(?![+=])', ' + ',statement)
                    statement=re.sub(r'(?<!-)\-(?![-=])', ' - ',statement)
                    statement=re.sub(r'\s+',' ',statement)
                    if statement.startswith('T x0 =') and len(statement)>96:
                        lines+=textwrap.wrap('    '+statement,width=100,subsequent_indent='        ',
                                             break_long_words=False,break_on_hyphens=False)
                    else:lines.append('    '+statement)
            else:lines.append(raw if not in_body else '    '+stripped)
        text='\n'.join(lines)+'\n'
    lines=text.splitlines()
    groups=[]
    current=[]
    for i,line in enumerate(lines):
        match=re.fullmatch(r'(\s*)([^=]+?)\s*(\+=|=)\s*(.*);',line)
        if match and len(line)<96:
            if current and len(match[1])!=len(current[-1][1][1]):
                groups.append(current);current=[]
            current.append((i,match))
        elif current:
            groups.append(current);current=[]
    if current:groups.append(current)
    for group in groups:
        width=max(len(match[2].rstrip()) for _,match in group)
        for i,match in group:
            lines[i]=match[1]+match[2].rstrip().ljust(width)+' '+match[3]+' '+match[4]+';'
    return '\n'.join(lines)+'\n'


def main():
    info=json.loads((REC/'start.json').read_text())
    assert subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()==info['branch']
    version='Existing rocFFT four-space and aligned-assignment style; no formatting dependency added.'
    changed=[]
    for radix in info['radices']:
        path=SRC/('device/generator/rtc_radix_functions/radix_%d.h'%radix)
        relative=str(path.relative_to(ROOT))
        original=subprocess.check_output(['git','show',info['base_commit']+':'+relative],cwd=ROOT,text=True)
        assert path.read_text()==original
        prototype=(EXP/('source/offline-prototypes/radix%d.prototype.h'%radix)).read_text()
        text=prototype
        if radix==5:
            text=text.replace('    T s = v0 + v1;',
                              '    // Both output pairs share the same cosine base.\n    T s = v0 + v1;')
        elif radix in [11,13,17]:
            text=text.replace('    T dp, dm;',
                              '    // Accumulate the even and odd parts before forming each output pair.\n    T dp, dm;') if radix==11 else text.replace(
                              ' T dp,dm;',
                              ' // Accumulate the even and odd parts before forming each output pair.\n T dp,dm;')
        path.write_text(format_straight_line(text,radix))
        assert tokens(path.read_text())==tokens(prototype),radix
        before=EXP/'source/baseline-headers'/path.name
        before.parent.mkdir(parents=True,exist_ok=True)
        before.write_text(original)
        changed.append(dict(radix=radix,path=relative,
                            before_sha256=hashlib.sha256(original.encode()).hexdigest(),
                            after_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            prototype_tokens_identical=True))
    evidence=dict(experiment='EXP-131',branch=info['branch'],base_commit=info['base_commit'],
                  formatting=version,files=changed,new_dispatch_conditions=0,new_compile_switches=0,
                  algorithm='Shared cosine base for radix-5; fixed coprime 2x5 radix-10; paired even/odd accumulators for radix-11/13/17.')
    (REC/'production-implementation.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps(evidence,indent=2))
    subprocess.run(['git','diff','--check'],cwd=ROOT,check=True)
    print(subprocess.check_output(['git','diff','--stat','--',str(SRC.relative_to(ROOT))],cwd=ROOT,text=True))


if __name__=='__main__':
    main()
