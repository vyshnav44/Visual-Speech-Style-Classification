"""Exact Stage11 temporal sampling with explicit uint8 RGB and bounded cleanup.

The decoder never changes windows, filters, timestamps, frame cap or image geometry.
Only the image2pipe output format is constrained to the RGB24 contract already
required by the frozen uint8 MediaPipe image path.
"""
import math,queue,re,select,os,subprocess,threading,time
from fractions import Fraction
import os
FFMPEG=os.environ.get('CCV2_FFMPEG','ffmpeg')

def command(path,start,media,rgb24=True):
    origin=media['stream_start'];a=origin+start;b=a+5.
    filt=(f"trim=start={a:.9f}:end={b:.9f},"
          f"select='isnan(prev_selected_t)+gt(floor((t-{a:.9f})*30+0.0000001),"
          f"floor((prev_selected_t-{a:.9f})*30+0.0000001))',showinfo")
    cmd=[FFMPEG,'-hide_banner','-nostdin','-loglevel','info','-threads','1',
         '-copyts','-ss',str(start),'-t','5','-i',str(path),'-an','-sn','-dn',
         '-filter_threads','1','-vf',filt,'-fps_mode','passthrough','-c:v','ppm']
    if rgb24:cmd+=['-pix_fmt','rgb24']
    return cmd+['-f','image2pipe','pipe:1']

def token(stream):
    raw=bytearray()
    while True:
        b=stream.read(1)
        if not b:raise EOFError('Truncated PPM stream')
        if b==b'#':
            while True:
                c=stream.read(1)
                if not c or c==b'\n':break
            continue
        if b.isspace():
            if raw:return bytes(raw)
        else:raw.extend(b)

def exact(stream,count,allow_empty=False):
    data=bytearray()
    while len(data)<count:
        b=stream.read(count-len(data))
        if not b:
            if allow_empty and not data:return None
            raise EOFError('Truncated decoded PPM frame')
        data.extend(b)
    return data

def cleanup(proc,thread=None,stop=None,terminate_seconds=2.,kill_seconds=2.,join_seconds=1.):
    """Close blocked writer's consumer first; terminate, then kill/reap with bounds.

    Stderr is drained by an interruptible os.read/select worker. No blocked
    buffered-reader lock is acquired by main-thread cleanup.
    """
    notes=[]
    if proc.stdout is not None:
        try:proc.stdout.close()
        except Exception as e:notes.append('stdout close: '+repr(e))
    if proc.poll() is None:
        try:proc.terminate()
        except ProcessLookupError:pass
        except Exception as e:notes.append('terminate: '+repr(e))
        try:proc.wait(timeout=terminate_seconds)
        except subprocess.TimeoutExpired:
            notes.append('FFmpeg required SIGKILL after bounded SIGTERM grace')
            try:proc.kill()
            except ProcessLookupError:pass
            except Exception as e:notes.append('kill: '+repr(e))
            try:proc.wait(timeout=kill_seconds)
            except Exception as e:notes.append('bounded kill/reap: '+repr(e))
        except Exception as e:notes.append('wait: '+repr(e))
    if stop is not None:stop.set()
    if thread is not None:
        thread.join(timeout=join_seconds)
        if thread.is_alive():notes.append('stderr drainer failed bounded join')
    if proc.stderr is not None:
        try:proc.stderr.close()
        except Exception as e:notes.append('stderr close: '+repr(e))
    return notes

def decoded_frames(path,start,media):
    yield from _frames(path,start,media,True)

def _frames(path,start,media,rgb24=True,audit=None):
    """rgb24=False is a diagnostic-only legacy-format control, never production."""
    import numpy as np
    cmd=command(path,start,media,rgb24);proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=0)
    timestamps=queue.Queue();error_tail=[];format_lines=[];timebase=[None];stop=threading.Event()
    def line(raw):
        text=raw.decode(errors='replace').strip();error_tail.append(text)
        if 'Video:' in text or text.startswith(('Input #','Output #')):format_lines.append(text)
        if len(error_tail)>40:error_tail.pop(0)
        match=re.search(r'config in time_base:\s*(\d+/\d+)',text)
        if match:timebase[0]=match[1]
        match=re.search(r'\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:([^ ]+)',text)
        if match:
            if not timebase[0]:timestamps.put(ValueError('Missing filter PTS time base'));return
            pts=int(match[1]);tb=timebase[0];timestamps.put((float(pts*Fraction(tb))-media['stream_start'],pts,tb))
    def stderr():
        buf=b''
        try:
            while not stop.is_set():
                rr,_,_=select.select([proc.stderr.fileno()],[],[],.1)
                if not rr:continue
                chunk=os.read(proc.stderr.fileno(),65536)
                if not chunk:break
                buf+=chunk
                while b'\n' in buf:
                    raw,buf=buf.split(b'\n',1);line(raw)
            if buf:line(buf)
        except Exception as e:
            if not stop.is_set():timestamps.put(e)
        finally:timestamps.put(None)
    thread=threading.Thread(target=stderr,daemon=True);thread.start();primary=None;count=0;previous=None;previous_slot=None
    try:
        while True:
            prefix=exact(proc.stdout,2,True)
            if prefix is None:break
            if prefix!=b'P6':raise ValueError('Expected PPM RGB output')
            width,height,maximum=int(token(proc.stdout)),int(token(proc.stdout)),int(token(proc.stdout))
            if audit is not None and 'first_ppm_header' not in audit:audit['first_ppm_header']=dict(magic='P6',width=width,height=height,maximum=maximum)
            if maximum!=255:raise ValueError(f'Unexpected pixel depth: PPM maximum={maximum}; expected255 (RGB24)')
            if width<=0 or height<=0:raise ValueError('Invalid decoded image dimensions')
            raw=exact(proc.stdout,width*height*3)
            info=timestamps.get(timeout=60)
            if info is None or isinstance(info,Exception):raise ValueError('Missing decoded PTS')
            t,pts,tb=info
            if not start<=t<start+5.:raise ValueError(f'Out-of-window source PTS {t}; expected[{start},{start+5})')
            slot=math.floor((t-start)*30+1e-7)
            if previous is not None and (t<=previous or slot<=previous_slot):raise ValueError('Duplicated, unordered or above-cap observations')
            if not 0<=slot<150:raise ValueError('Native frame outside target sampling slots')
            previous=t;previous_slot=slot;count+=1
            yield np.frombuffer(raw,dtype=np.uint8).reshape(height,width,3),t,pts,tb,cmd
        if proc.wait(timeout=30)!=0:raise RuntimeError('\n'.join(error_tail))
        if not count:raise ValueError('No native frames in selected window')
    except BaseException as e:
        primary=e;raise
    finally:
        notes=cleanup(proc,thread,stop)
        if audit is not None:audit.update(command=cmd,stderr_tail=error_tail,format_lines=format_lines,cleanup_notes=notes,returncode=proc.poll(),frames=count)
        if primary is not None:
            for note in notes:
                if hasattr(primary,'add_note'):primary.add_note(note)
        elif notes:raise RuntimeError('Decoder cleanup: '+'; '.join(notes))
