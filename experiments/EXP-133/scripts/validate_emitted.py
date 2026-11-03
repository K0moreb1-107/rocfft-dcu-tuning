#!/usr/bin/env python3
"""Execute extracted emitted transpose read/barrier/write phases on a CPU. No GPU API."""
from pathlib import Path
import re, subprocess, json, hashlib, datetime
ROOT=Path('/public/home/zhangkewei/zr')
OUT=ROOT/'experiments/EXP-133/artifacts/preflight/emitted-transpose-cpu'
SRC=ROOT/'rocm-libraries-rocm-7.2.2/projects/rocfft/library/src/device/generator'
EMIT=ROOT/'experiments/EXP-133/artifacts/preflight/host-generator/generated'
OUT.mkdir(parents=True,exist_ok=True)
helper_source=(SRC/'real_transform_common.h').read_text()
helpers=helper_source.split('R"src(',1)[1].split(')src"',1)[0]
# Instrument only terminal raw IO. Callback dispatch and all pair arithmetic are unchanged.
assert helpers.count('return p[i];')==2 and helpers.count('p[i] = v;')==2
helpers=helpers.replace('return p[i];','return checked_read(p, i);').replace('p[i] = v;','checked_write(p, i, v);')
PRELUDE=r'''
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#define __device__
#define __host__
#define __forceinline__ inline
#define ROCFFT_CALLBACKS_ENABLED 1
struct C { double x,y; };
static_assert(sizeof(C)==2*sizeof(double));
using Z=std::complex<double>;
template<class T> using real_type_t=double;
enum class CallbackType { NONE,USER_LOAD_STORE,USER_LOAD_STORE_R2C,USER_LOAD_STORE_C2R };
template<class T> struct callback_type { using load=T(*)(T*,size_t,void*,void*); using store=void(*)(T*,size_t,T,void*,void*); };
struct Dim {size_t x=0,y=0,z=0;};
Dim threadIdx,blockIdx;
constexpr double PI=3.141592653589793238462643383279502884;
Z asz(C v){return {v.x,v.y};} C asc(Z v){return {v.real(),v.imag()};}
struct Region { C* base=nullptr; size_t slots=0; std::vector<int> expected,reads,writes,cbreads,cbwrites; };
Region input_region,output_region;
size_t phase_n=0;
size_t kernel_runs=0,stage_comparisons=0,pipeline_comparisons=0;
double max_error=0;
std::string active_case;
void need(bool ok,const std::string& what){if(!ok)throw std::runtime_error(active_case+": "+what);}
template<class T> size_t raw_offset(Region& r,T* p,size_t i){
 auto addr=reinterpret_cast<uintptr_t>(p),base=reinterpret_cast<uintptr_t>(r.base);
 need(addr>=base && (addr-base)%sizeof(double)==0,"misaligned or wrong pointer");
 size_t start=(addr-base)/sizeof(double), width=sizeof(T)/sizeof(double),total=2*r.slots;
 need(start<=total && i<=total/width && i*width<=total-start && width<=total-start-i*width,"raw IO outside buffer");
 return start+i*width;
}
template<class T> T checked_read(T* p,size_t i){
 auto k=raw_offset(input_region,p,i);size_t w=sizeof(T)/sizeof(double);
 for(size_t j=0;j<w;j++){need(input_region.expected[k+j],"read padding");need(++input_region.reads[k+j]==1,"duplicate input read");}
 T v;std::memcpy(&v,reinterpret_cast<double*>(input_region.base)+k,sizeof(T));return v;
}
template<class T> void checked_write(T* p,size_t i,T v){
 auto k=raw_offset(output_region,p,i);size_t w=sizeof(T)/sizeof(double);
 for(size_t j=0;j<w;j++){need(output_region.expected[k+j],"write padding");need(++output_region.writes[k+j]==1,"duplicate output write");}
 std::memcpy(reinterpret_cast<double*>(output_region.base)+k,&v,sizeof(T));
}
double load_value(double v,size_t i){return 1.125*v+0.03125*double(i%7)-0.02;}
Z load_value(Z v,size_t i){return {0.9*v.real()-0.3*v.imag()+0.03125*double(i%11),0.2*v.real()+1.1*v.imag()-0.015625*double(i%13)};}
double store_value(double v,size_t i){return -0.75*v+0.015625*double(i%5)+0.01;}
Z store_value(Z v,size_t i){return {0.7*v.real()+0.15*v.imag()+0.0078125*double(i%17),-0.2*v.real()+0.8*v.imag()-0.00390625*double(i%19)};}
template<class T> void callback_count(Region& r,T* p,size_t i,bool write){auto k=raw_offset(r,p,i);size_t w=sizeof(T)/sizeof(double);auto& count=write?r.cbwrites:r.cbreads;for(size_t j=0;j<w;j++)++count[k+j];}
double load_real(double*p,size_t i,void*,void*){callback_count(input_region,p,i,false);return load_value(checked_read(p,i),i);}
C load_complex(C*p,size_t i,void*,void*){callback_count(input_region,p,i,false);return asc(load_value(asz(checked_read(p,i)),i));}
void store_real(double*p,size_t i,double v,void*,void*){callback_count(output_region,p,i,true);checked_write(p,i,store_value(v,i));}
void store_complex(C*p,size_t i,C v,void*,void*){callback_count(output_region,p,i,true);checked_write(p,i,asc(store_value(asz(v),i)));}
Z phase(size_t i,size_t n,int dir){return std::polar(1.0,dir*2*PI*double(i)/double(n));}
#define TWIDDLE_STEP_MUL_FWD(F,T,I,V) do {V=asc(asz(V)*phase((I),phase_n,-1));}while(false)
#define TWIDDLE_STEP_MUL_INV(F,T,I,V) do {V=asc(asz(V)*phase((I),phase_n,1));}while(false)
'''
wrappers=[]; entries=[]; evidence=[]
for p in sorted(EMIT.glob('t-*.cpp')):
 m=re.fullmatch(r't-(\d+)-(\d+)-(8|9|10)-(-?1)-(0|1)\.cpp',p.name);assert m,p
 l,r,role,direction,cb=map(int,m.groups())
 if (l,r)==(3179,289):continue
 source=p.read_text();global_part=source[source.rindex('extern "C"'):]
 sig=re.search(r'void\s+\w+(\([^{}]*\))\s*\{',global_part);assert sig,p
 body=global_part[sig.end():].rsplit('}',1)[0]
 assert body.count('__syncthreads();')==1,p
 read,write=body.split('__syncthreads();')
 shared=re.findall(r'__shared__ scalar_type (\w+)\[32\]\[33\];',read)
 assert len(shared)==(2 if role==9 else 1),p
 read=re.sub(r'__shared__ scalar_type \w+\[32\]\[33\];\n?','',read)
 at=read.index('if(tr_x <');common=read[:at];read_work=read[at:]
 domain=re.search(r'if\(tr_x < (\d+) && tr_y < (\d+)\)',read_work);assert domain,p
 dx,dy=map(int,domain.groups());blocks=((dx+31)//32)*((dy+31)//32)
 index=len(entries);ns='emitted_'+str(index)
 cbtype='NONE' if not cb else 'USER_LOAD_STORE_R2C' if role==8 and direction==-1 else 'USER_LOAD_STORE_C2R' if role==10 and direction==1 else 'USER_LOAD_STORE'
 arrays='\n'.join('C '+x+'[32][33]; for(auto& row:'+x+') for(auto& v:row) v={NAN,NAN};' for x in shared)
 wrapper='namespace '+ns+' { using scalar_type=C; constexpr CallbackType cbtype=CallbackType::'+cbtype+';\nvoid run'+sig[1]+' {\nfor(size_t block=0;block<'+str(blocks)+';block++){blockIdx={block,0,0};\n'+arrays+'\nfor(size_t ty=0;ty<32;ty++)for(size_t tx=0;tx<32;tx++){threadIdx={tx,ty,0};\n'+common+read_work+'\n}\nfor(size_t ty=0;ty<32;ty++)for(size_t tx=0;tx<32;tx++){threadIdx={tx,ty,0};\n'+common+write+'\n}\n}\n}\n}\n'
 wrappers.append(wrapper); entries.append('{'+f'{l},{r},{role},{direction},{cb},'+ns+'::run,"'+p.name+'"}')
 evidence.append({'source':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'read_write_barriers':1,'cpu_blocks':blocks,'domain':[dx,dy]})
HARNESS=r'''
using Fn=void(*)(C*,C*,const C*,const C*,const size_t,const size_t,const size_t,const size_t,void*,void*,unsigned int,void*,void*);
struct Variant {size_t l,r;int role,dir;bool callbacks;Fn run;const char* source;};
std::vector<Variant> variants={ENTRIES};
struct Layout {size_t rows,cols,pitch;std::vector<C> data;};
Layout layout(size_t rows,size_t cols,size_t pad){return {rows,cols,cols+pad,std::vector<C>(rows*(cols+pad),C{NAN,NAN})};}
size_t index(const Layout& a,size_t i){return (i/a.cols)*a.pitch+i%a.cols;}
void setup(Region& region,Layout& a){region={};region.base=a.data.data();region.slots=a.data.size();size_t n=2*region.slots;region.expected.resize(n);region.reads.resize(n);region.writes.resize(n);region.cbreads.resize(n);region.cbwrites.resize(n);for(size_t i=0;i<a.rows*a.cols;i++){region.expected[2*index(a,i)]=region.expected[2*index(a,i)+1]=1;}}
Z get(const Layout& a,size_t i){return asz(a.data[index(a,i)]);}
void set(Layout& a,size_t i,Z z){a.data[index(a,i)]=asc(z);}
double sample(size_t i,int pattern){if(pattern==1)return i==0?0.75:i==3?-1.25:0; if(pattern==2)return (double(i%41)-20)*0.0625;return std::sin(0.137*double(i+1))+0.31*std::cos(0.073*double(i+2));}
std::vector<Z> post(const std::vector<Z>& f){size_t d=f.size();std::vector<Z> h(d+1);h[0]={f[0].real()+f[0].imag(),0};h[d]={f[0].real()-f[0].imag(),0};for(size_t k=1;k<d;k++){auto a=f[k],b=std::conj(f[d-k]);h[k]=0.5*(a+b)-Z(0,0.5)*phase(k,2*d,-1)*(a-b);}return h;}
std::vector<Z> pre(const std::vector<Z>& h){size_t d=h.size()-1;std::vector<Z> z(d);z[0]={h[0].real()+h[d].real(),h[0].real()-h[d].real()};for(size_t k=1;k<d;k++){auto a=h[k],b=std::conj(h[d-k]);z[k]=a+b+Z(0,1)*phase(k,2*d,1)*(a-b);}return z;}
std::vector<Z> reference(const Variant& v,const Layout& in){size_t l=v.l,r=v.r,n=2*l*r,m=l*r;std::vector<Z> out(v.role==10&&v.dir==-1?m+1:m);
 auto loadc=[&](size_t i){auto z=get(in,i);return v.callbacks&&v.role==8?load_value(z,i):z;};
 auto loadr=[&](size_t i){auto z=get(in,i/2);double a=i%2?z.imag():z.real();return v.callbacks&&v.role==8?load_value(a,i):a;};
 auto emitc=[&](size_t i,Z z){out[i]=v.callbacks&&v.role==10?store_value(z,i):z;};
 auto emitr=[&](size_t i,double z){if(v.callbacks&&v.role==10)z=store_value(z,i);if(i%2)out[i/2].imag(z);else out[i/2].real(z);};
 if(v.role==8&&v.dir==-1){for(size_t b=0;b<r;b++)for(size_t a=0;a<l;a++)out[b*l+a]={loadr(2*r*a+b),loadr(2*r*a+r+b)};}
 if(v.role==8&&v.dir==1){for(size_t a=1;a<r;a++)for(size_t j=0;j<l;j++){size_t k=a+2*r*j;Z z=loadc(k<=m?k:n-k);if(k>m)z=std::conj(z);out[a*l+j]=z;}std::vector<Z> h(l+1);for(size_t t=0;t<=l;t++)h[t]=loadc(r*t);auto p=pre(h);for(size_t j=0;j<l;j++)out[j]=p[j];}
 if(v.role==9&&v.dir==-1){for(size_t b=0;b<r;b++){std::vector<Z> f(l);for(size_t a=0;a<l;a++)f[a]=get(in,b*l+a);auto h=post(f);for(size_t a=1;a<l;a++)out[a*r+b]=h[a]*phase(a*b,n,-1);}auto s=[&](size_t j){auto f=get(in,(j%r)*l);return j<r?f.real():f.imag();};for(size_t j=0;j<r;j++)out[j]={s(2*j),s(2*j+1)};}
 if(v.role==9&&v.dir==1){for(size_t b=0;b<l;b++){std::vector<Z> h(r+1);for(size_t a=1;a<r;a++)h[a]=get(in,a*l+b)*phase(a*b,n,1);auto z=pre(h);for(size_t a=1;a<r;a++)out[b*r+a]=z[a];}auto s=[&](size_t j){auto z=get(in,j/2);return j%2?z.imag():z.real();};for(size_t b=0;b<l;b++)out[b*r]={s(b),s(b+l)};}
 if(v.role==10&&v.dir==-1){for(size_t a=1;a<l;a++)for(size_t j=0;j<r;j++){size_t k=2*l*j+a;Z z=get(in,a*r+j);if(k>m)z=std::conj(z);emitc(k<=m?k:n-k,z);}std::vector<Z> f(r);for(size_t j=0;j<r;j++)f[j]=get(in,j);auto h=post(f);for(size_t t=0;t<=r;t++)emitc(l*t,h[t]);}
 if(v.role==10&&v.dir==1){for(size_t b=0;b<l;b++)for(size_t a=0;a<r;a++){auto z=get(in,b*r+a);emitr(2*l*a+b,z.real());emitr(2*l*a+l+b,z.imag());}}
 return out;
}
void compare(const std::vector<Z>& got,const std::vector<Z>& ref){need(got.size()==ref.size(),"comparison shape");for(size_t i=0;i<ref.size();i++){need(std::isfinite(got[i].real())&&std::isfinite(got[i].imag()),"uninitialized shared/output value at "+std::to_string(i));double err=std::abs(got[i]-ref[i])/(1+std::abs(ref[i]));max_error=std::max(max_error,err);need(err<3e-12,"reference mismatch at "+std::to_string(i)+" error="+std::to_string(err));}}
std::vector<Z> execute(const Variant& v,size_t pin,size_t pout,int pattern,const std::vector<Z>* supplied=nullptr){
 size_t l=v.l,r=v.r,m=l*r,n=2*m;active_case=std::string(v.source)+" padding="+std::to_string(pin)+","+std::to_string(pout)+" pattern="+std::to_string(pattern);
 Layout in=v.role==8?layout(1,m+(v.dir==1),0):v.role==9?layout(r,l,pin):layout(l,r,pin);
 Layout out=v.role==10?layout(1,m+(v.dir==-1),0):v.role==8?layout(r,l,pout):layout(l,r,pout);
 if(supplied)need(supplied->size()==in.rows*in.cols,"supplied input shape");
 for(size_t i=0;i<in.rows*in.cols;i++)set(in,i,supplied?(*supplied)[i]:Z(sample(2*i,pattern),sample(2*i+1,pattern)));
 auto expected=reference(v,in); setup(input_region,in);setup(output_region,out);
 size_t d=v.role==8?(v.dir==1?l:0):v.role==9?(v.dir==-1?l:r):(v.dir==-1?r:0);
 std::vector<C> local(std::max<size_t>(1,(d+1)/2));for(size_t i=0;i<local.size();i++)local[i]=asc(phase(i,std::max<size_t>(1,2*d),-1));
 phase_n=n;size_t si0=1,si1=v.role==10?in.pitch:in.pitch,so0=out.pitch,so1=1;
 if(v.role==8){si0=1;si1=r;}if(v.role==10){so0=l;so1=1;}
 void* loadfn=v.role==8&&v.dir==-1?reinterpret_cast<void*>(load_real):reinterpret_cast<void*>(load_complex);
 void* storefn=v.role==10&&v.dir==1?reinterpret_cast<void*>(store_real):reinterpret_cast<void*>(store_complex);
 v.run(in.data.data(),out.data.data(),nullptr,local.data(),si0,si1,so0,so1,loadfn,nullptr,0,storefn,nullptr);kernel_runs++;
 for(size_t i=0;i<input_region.expected.size();i++){int want=input_region.expected[i];need(input_region.reads[i]==want,"input element coverage at "+std::to_string(i));need(input_region.cbreads[i]==(v.callbacks&&v.role==8?want:0),"input callback coverage");}
 for(size_t i=0;i<output_region.expected.size();i++){int want=output_region.expected[i];need(output_region.writes[i]==want,"output element coverage at "+std::to_string(i));need(output_region.cbwrites[i]==(v.callbacks&&v.role==10?want:0),"output callback coverage");if(!want)need(std::isnan(reinterpret_cast<double*>(out.data.data())[i]),"modified padding");}
 std::vector<Z> result(out.rows*out.cols);for(size_t i=0;i<result.size();i++)result[i]=get(out,i);compare(result,expected);stage_comparisons++;return result;
}
const Variant& find(size_t l,size_t r,int role,int dir,bool cb){for(auto& v:variants)if(v.l==l&&v.r==r&&v.role==role&&v.dir==dir&&v.callbacks==cb)return v;throw std::runtime_error("variant missing");}
std::vector<Z> row_fft(const std::vector<Z>& input,size_t d,int dir){std::vector<Z> out(input.size());std::vector<Z> roots(d);for(size_t i=0;i<d;i++)roots[i]=phase(i,d,dir);for(size_t base=0;base<input.size();base+=d)for(size_t k=0;k<d;k++){Z s=0;for(size_t j=0;j<d;j++)s+=input[base+j]*roots[(j*k)%d];out[base+k]=s;}return out;}
void pipeline(size_t l,size_t r,int dir,bool cb,size_t pin,size_t pout,int pattern){size_t n=2*l*r,m=l*r;std::vector<Z> input(m+(dir==1));for(size_t i=0;i<input.size();i++)input[i]={sample(2*i,pattern),sample(2*i+1,pattern)};
 auto t1=execute(find(l,r,8,dir,cb),pin,pout,pattern,&input);auto f=row_fft(t1,l,dir);auto t2=execute(find(l,r,9,dir,cb),pin,pout,pattern,&f);auto y=row_fft(t2,r,dir);auto got=execute(find(l,r,10,dir,cb),pin,pout,pattern,&y);
 std::vector<Z> ref(m+(dir==-1));
 if(dir==-1){std::vector<Z> x(n);for(size_t j=0;j<n;j++){double v=j%2?input[j/2].imag():input[j/2].real();x[j]=cb?load_value(v,j):v;}auto h=row_fft(x,n,-1);for(size_t k=0;k<=m;k++)ref[k]=cb?store_value(h[k],k):h[k];}
 else{std::vector<Z> h(n);for(size_t k=0;k<=m;k++){h[k]=cb?load_value(input[k],k):input[k];if(k==0||k==m)h[k].imag(0);}for(size_t k=m+1;k<n;k++)h[k]=std::conj(h[n-k]);auto x=row_fft(h,n,1);for(size_t j=0;j<n;j++){double v=cb?store_value(x[j].real(),j):x[j].real();if(j%2)ref[j/2].imag(v);else ref[j/2].real(v);}}
 active_case="pipeline L="+std::to_string(l)+" R="+std::to_string(r)+" dir="+std::to_string(dir)+" cb="+std::to_string(cb);compare(got,ref);pipeline_comparisons++;
}
int main(){try{for(auto& v:variants)for(auto pads:std::vector<std::pair<size_t,size_t>>{{0,0},{1,7},{7,1}})for(int pattern=0;pattern<3;pattern++)execute(v,pads.first,pads.second,pattern);
 for(auto geo:std::vector<std::pair<size_t,size_t>>{{1,1},{3,5},{4,6}})for(int dir:{-1,1})for(bool cb:{false,true})for(auto pads:std::vector<std::pair<size_t,size_t>>{{0,0},{1,7},{7,1}})for(int pattern=0;pattern<3;pattern++)pipeline(geo.first,geo.second,dir,cb,pads.first,pads.second,pattern);
 std::cout<<std::setprecision(17)<<"{\"complete\":true,\"source_variants\":"<<variants.size()<<",\"kernel_body_runs\":"<<kernel_runs<<",\"isolated_stage_comparisons\":"<<stage_comparisons<<",\"full_pipeline_comparisons\":"<<pipeline_comparisons<<",\"max_scaled_error\":"<<max_error<<",\"gpu_execution\":false}"<<std::endl;return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}}
'''
code=PRELUDE+'\n'+helpers+'\n'+'\n'.join(wrappers)+'\n'+HARNESS.replace('ENTRIES',',\n'.join(entries))
(OUT/'emitted_cpu.cpp').write_text(code)
(OUT/'source-manifest.json').write_text(json.dumps({'generated':evidence,'helper_source':str(SRC/'real_transform_common.h'),'helper_sha256':hashlib.sha256((SRC/'real_transform_common.h').read_bytes()).hexdigest()},indent=2)+'\n')
command=['g++','-std=c++17','-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer','-fno-strict-aliasing',str(OUT/'emitted_cpu.cpp'),'-o',str(OUT/'emitted_cpu')]
start=datetime.datetime.now(datetime.timezone.utc).isoformat()
p=subprocess.run(command,capture_output=True,text=True)
(OUT/'compile.out').write_text(p.stdout);(OUT/'compile.err').write_text(p.stderr)
if p.returncode:raise RuntimeError('host compile failed: '+p.stderr[-6000:])
p=subprocess.run([str(OUT/'emitted_cpu')],capture_output=True,text=True)
(OUT/'run.out').write_text(p.stdout);(OUT/'run.err').write_text(p.stderr)
report={'started_utc':start,'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'compile_command':command,'returncode':p.returncode,'gpu_api_calls':False,'generated_body_method':'Exact extern-C function read/write statements, shared declarations hoisted per block, every 32x32 thread read phase before every write phase; one barrier per generated body.','io_instrumentation':'Only terminal p[i] raw helper accesses replaced by checked IO; real callback dispatch and pair arithmetic extracted unchanged from real_transform_common.h.','phase_boundary':'Global TWIDDLE_STEP_MUL uses std::complex exp, verifying sign/exponent/address but not device segmented lookup or table allocation.','limits':['CPU block barrier schedule is not GPU concurrency or performance proof.','Skipped generated geometry 3179/289.','Full pipeline DFT reference only for 1/1,3/5,4/6; larger geometries check each emitted stage independently.','No merged RR butterfly execution; its generated HIP syntax is covered separately.']}
if p.returncode==0:
    report.update(json.loads(p.stdout))
    report['stage_reference_comparisons'] = report.pop('isolated_stage_comparisons')
    report['isolated_stage_runs'] = len(entries) * 9
    report['pipeline_stage_runs'] = report['full_pipeline_comparisons'] * 3
    report['reproduce'] = 'python3 -B experiments/EXP-133/scripts/validate_emitted.py'
else:report.update(complete=False,error=p.stderr[-6000:])
report['source_manifest']=str(OUT/'source-manifest.json')
(OUT/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
record=ROOT/'experiments/EXP-133/records/implementation-20261103/emitted-transpose-cpu.json'
record.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2))
if p.returncode:raise SystemExit(p.returncode)
