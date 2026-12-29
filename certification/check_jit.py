"""Check actual JIT polynomial and differentiation output via exact Tarskian u64."""
import csv, hashlib, json,sys
from pathlib import Path
import tarskian as t
def require(ok,msg):
    if not ok:raise ValueError(msg)
def verify(path):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==4096,"receipt length")
    ctx=t.context_new();require(ctx!=0,'context')
    handles=[]
    try:
        for _ in range(3):
            h=t.alloc(ctx,len(rows));require(h!=0,'alloc');handles.append(h)
        a,b,o=handles
        for i,row in enumerate(rows):
            x,y=(37*i+1)%65536,(61*i+7)%65536
            require((int(row['a']),int(row['b']))==(x,y),'input identity')
            require(t.set(ctx,a,i,x)==0,'set a');require(t.set(ctx,b,i,y)==0,'set b')
        programs=[
           ([(1,0),(2,0),(5,0),(3,2),(5,0),(1,0),(4,0),(2,0),(3,3),(5,0),(4,0)],'scalar','simd',5),
           ([(2,0),(3,2),(5,0),(3,1),(4,0)],'da_scalar','da_simd',2),
           ([(1,0),(3,2),(5,0),(3,3),(4,0)],'db_scalar','db_simd',2),
        ]
        for instructions,scalar,simd,_ in programs:
            p=t.program_new(ctx);require(p!=0,'program')
            try:
                for op,arg in instructions:require(t.program_push(ctx,p,op,arg)==0,'push')
                require(t.program_seal(ctx,p)==0,'seal')
                j=t.submit(ctx,p,a,b,o);require(j!=0,'submit');require(t.wait(ctx,j)==0,'wait')
                for i,row in enumerate(rows):
                    x=int(row['a']);y=int(row['b'])
                    reference=2*x*y+x+3*y if scalar=='scalar' else (2*y+1 if scalar=='da_scalar' else 2*x+3)
                    result=t.get(ctx,o,i)
                    require(t.last_error()==0 and result==reference==int(row[scalar])==int(row[simd]),f'mismatch {i} {scalar}')
            finally:require(t.program_drop(ctx,p)==0,'drop program')
    finally:
        for h in reversed(handles):require(t.free(ctx,h)==0,'free')
        require(t.context_drop(ctx)==0,'drop context')
    return {'rows':len(rows),'actual_native_values':6*len(rows),'tarskian_output_lanes':3*len(rows),'tarskian_integer_operations':sum(p[3] for p in programs)*len(rows),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'scope':'finite exact u64-compatible polynomial and analytical derivatives; no floating-point or arbitrary JIT correctness theorem'}
if __name__=='__main__':print(json.dumps(verify(Path(sys.argv[1])),indent=2))
