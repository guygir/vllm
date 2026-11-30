"""Bounded local receipt reader. Observation time is consumer availability.

Single writer, newline-delimited JSON, exclusive run-specific path. This module
has no routing-policy side effects and does not equate P publication with GPU
completion. A partial line remains pending; malformed/duplicate/future input
fails rather than silently changing the sample set.
"""
import json,math,os,stat

class CompletionFeed:
    def __init__(self,path,run_id,max_read_bytes=65536,max_record_bytes=16384):
        self.path=path;self.run_id=run_id;self.max_read_bytes=max_read_bytes
        self.max_record_bytes=max_record_bytes;self.offset=0;self.buffer=b''
        self.seen=set();self.identity=None;self.last_available=None;self.failed=False

    def poll(self,clock,accept):
        if self.failed:raise RuntimeError('feed reader failed; no retry')
        try:return self._poll(clock,accept)
        except BaseException:
            self.failed=True
            raise

    def _poll(self,clock,accept):
        try:fd=os.open(self.path,os.O_RDONLY|os.O_NOFOLLOW)
        except FileNotFoundError:return {'accepted':0,'missing':True,'offset':self.offset}
        try:
            st=os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_nlink!=1 or st.st_uid!=os.getuid():raise ValueError('unowned or nonregular feed')
            identity=(st.st_dev,st.st_ino)
            if self.identity is not None and identity!=self.identity:raise ValueError('feed replaced')
            self.identity=identity
            if st.st_size<self.offset:raise ValueError('feed truncated')
            data=os.pread(fd,self.max_read_bytes,self.offset);self.offset+=len(data)
        finally:os.close(fd)
        self.buffer+=data;accepted=0
        while b'\n' in self.buffer:
            line,self.buffer=self.buffer.split(b'\n',1)
            if len(line)>self.max_record_bytes:raise ValueError('receipt too large')
            r=json.loads(line);rid=r['native_request_id'];published=r['observation_available_at']
            if not isinstance(rid,str) or not rid or rid in self.seen:raise ValueError('invalid or duplicate identity')
            if r['run_id']!=self.run_id:raise ValueError('wrong run')
            available=clock()
            if not all(math.isfinite(t) for t in [published,available]) or published>available:raise ValueError('future/nonfinite publication')
            if self.last_available is not None and available<self.last_available:raise ValueError('consumer clock reversed')
            observed={**r,'client_request_id':r['request_id'],'request_id':rid,
                      'publisher_available_at':published,'observation_available_at':available}
            accept(observed) # Fail-stop on callback error; caller must not retry.
            self.seen.add(rid);self.last_available=available;accepted+=1
        if len(self.buffer)>self.max_record_bytes:raise ValueError('unterminated oversized receipt')
        return {'accepted':accepted,'missing':False,'offset':self.offset,'partial_bytes':len(self.buffer),'read_budget_exhausted':len(data)==self.max_read_bytes}
