"""Compare fixed-Huffman streams with the unmodified emitter, including window wrap."""
from pathlib import Path
import subprocess
import sys
import tempfile

from optimize import accelerate_png

TEST = r'''
fn check(data: &[u8]) {
    assert_eq!(before::checksum(data), after::checksum(data));
    assert!(before::deflate(data) == after::deflate(data), "input length {}", data.len());
}

fn main() {
    for n in [0,1,2,3,4,7,8,9,257,258,259,5552,5553,32767,32768,32769,65536,524289,1048576,1245203,5123410] {
        check(&vec![255;n]);
        let mut s = 391u32;
        let mut data:Vec<_> = (0..n).map(|_| {
            s=s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s>>24) as u8
        }).collect();
        check(&data);
        // Repeated blocks at the maximum representable backward distance.
        if n>=65536 { data.copy_within(0..32768,32768); }
        check(&data);
        for x in &mut data { *x &= 7; }
        check(&data);
    }
    println!("PASS: 84 identical deflate streams and checksums");
}
'''


def main(rustc):
    root=Path(__file__).resolve().parents[2]
    ns={}
    p=root/'tools/metal/compat.py'
    exec(compile(p.read_text('utf8'),str(p),'exec'),ns)
    def convert(name):
        return ns['convert'](name,(root/'src'/(name+'.rt')).read_text('utf8'))
    with tempfile.TemporaryDirectory() as tmp:
        wd=Path(tmp)
        for name in ['at','real','conv']:
            (wd/(name+'.rs')).write_text(convert(name),'utf8')
        script='mod at; mod real; mod conv;\n'
        old=convert('export')
        for tag,code in [('before',old),('after',accelerate_png(old))]:
            start=code.index('struct BitWriter {')
            end=code.index('/// RGB or RGBA 8-bit PNG.',start)
            script+='mod '+tag+' {\nuse crate::at::*;\nuse crate::conv::*;\n'+code[start:end]
            script+='pub fn checksum(b:&[u8])->u32 { adler(b) }\n}\n'
        (wd/'main.rs').write_text(script+TEST,'utf8')
        exe=wd/'test.exe'
        subprocess.run([rustc,'--edition=2021','-O','-A','warnings','main.rs','-o',exe],cwd=wd,check=True)
        subprocess.run([exe],cwd=wd,check=True)


if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else 'rustc')
