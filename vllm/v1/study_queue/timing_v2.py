"""V2-runner forward stream timing; no device-wide sync, dummy work excluded."""
import threading,time,queue
from vllm.v1.study_queue.trace import emit,enabled,forward_category

def begin(runner,scheduler_output,dummy_run):
    if not enabled() or dummy_run:return None
    tokens=dict(scheduler_output.num_scheduled_tokens)
    if not tokens or sum(tokens.values())<=0:raise ValueError('forward without scheduled work')
    if getattr(runner,'_qbench_v2_error',None):raise RuntimeError(runner._qbench_v2_error)
    import torch
    if not hasattr(runner,'_qbench_v2_queue'):
        runner._qbench_v2_queue=queue.Queue(maxsize=1024);runner._qbench_v2_id=0
        device=torch.cuda.current_device()
        def collect():
            try:
                with torch.cuda.device(device):
                    while True:
                        ident,start,end,tokens,category=runner._qbench_v2_queue.get()
                        deadline=time.monotonic()+120
                        while not end.query():
                            if time.monotonic()>deadline:raise TimeoutError('CUDA event completion bound')
                            time.sleep(.005)
                        emit(category+'_cuda_complete',batch_id=ident,elapsed_ms=start.elapsed_time(end),scheduled_tokens=tokens,scope='v2_forward_stream_elapsed_not_kernel_busy_sum')
                        runner._qbench_v2_queue.task_done()
            except BaseException as exc:
                runner._qbench_v2_error=repr(exc);emit('model_forward_timing_failure',error=repr(exc))
        threading.Thread(target=collect,daemon=True,name='study-v2-cuda-reader').start()
        emit('model_runner_timing_bound',runner='vllm.v1.worker.gpu.model_runner.GPUModelRunner',dummy_excluded=True)
    runner._qbench_v2_id+=1
    ident=runner._qbench_v2_id;start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
    category=forward_category(tokens)
    emit(category+'_cuda_submitted',batch_id=ident,scheduled_tokens=tokens)
    start.record();return ident,start,end,tokens,category

def finish(runner,ticket):
    if ticket is None:return
    ident,start,end,tokens,category=ticket;end.record();runner._qbench_v2_queue.put_nowait(ticket)
