"""Opt-in CUDA-event timing around model forward, queried asynchronously.
Not sum of kernel busy time; stream dependencies remain part of forward elapsed.
No device-wide synchronization is added. All submitted pairs must be recovered.
"""
import functools,threading,time,queue,os
from vllm.v1.study_queue.trace import emit,enabled

def install(cls):
    original_execute=cls.execute_model;original_forward=cls._model_forward
    @functools.wraps(original_execute)
    def execute(self,scheduler_output,*a,**kw):
        if enabled():
            self._qbench_scheduled=dict(scheduler_output.num_scheduled_tokens)
            if getattr(self,'_qbench_timing_error',None):raise RuntimeError(self._qbench_timing_error)
        return original_execute(self,scheduler_output,*a,**kw)
    @functools.wraps(original_forward)
    def forward(self,*a,**kw):
        if not enabled():return original_forward(self,*a,**kw)
        import torch
        if not hasattr(self,'_qbench_timing_queue'):
            self._qbench_timing_queue=queue.Queue(maxsize=1024);self._qbench_timing_id=0
            device=torch.cuda.current_device()
            def collect():
                try:
                    with torch.cuda.device(device):
                        while True:
                            ident,start,end,metadata=self._qbench_timing_queue.get()
                            deadline=time.monotonic()+120
                            while not end.query():
                                if time.monotonic()>deadline:raise TimeoutError('CUDA event completion bound')
                                time.sleep(.005)
                            emit('model_forward_cuda_complete',batch_id=ident,elapsed_ms=start.elapsed_time(end),scheduled_tokens=metadata,scope='forward_stream_elapsed_not_kernel_busy_sum')
                except BaseException as exc:
                    self._qbench_timing_error=repr(exc);emit('model_forward_timing_failure',error=repr(exc))
            threading.Thread(target=collect,daemon=True,name='study-cuda-event-reader').start()
        self._qbench_timing_id+=1;ident=self._qbench_timing_id;metadata=dict(getattr(self,'_qbench_scheduled',{}))
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        emit('model_forward_cuda_submitted',batch_id=ident,scheduled_tokens=metadata)
        start.record();result=original_forward(self,*a,**kw);end.record()
        self._qbench_timing_queue.put_nowait((ident,start,end,metadata));return result
    cls.execute_model=execute;cls._model_forward=forward
