"""OS start identity is required evidence, rather than an uninterpreted command."""
import calendar
from datetime import datetime,timezone
import ctypes
import pytest


def process_record(pid=13,start='2026-11-05T00:00:00.123456+00:00',observed='2026-11-05T00:00:59+00:00'):
    value=datetime.fromisoformat(start)
    return {'format':'sec-os-process-start-v1','source':'darwin.proc_pidinfo.PROC_PIDTBSDINFO','status':'passed',
        'process_id':pid,'start_unix_seconds':calendar.timegm(value.utctimetuple()),
        'start_microseconds':value.microsecond,'started_utc':start,'observed_utc':observed}


@pytest.mark.parametrize('mutation',['failed','pid','microseconds','future','iso'])
def test_required_process_identity_rejects_incoherent_start(mutation):
    from sec.process_identity import process_key
    record=process_record()
    if mutation=='failed':record['status']='unavailable'
    elif mutation=='pid':record['process_id']=0
    elif mutation=='microseconds':record['start_microseconds']=1000000
    elif mutation=='future':record['observed_utc']='2026-11-04T23:59:59+00:00'
    else:record['started_utc']='2026-11-05T00:00:00.123457+00:00'
    with pytest.raises(ValueError):process_key(record)


def test_pid_reuse_is_distinct_but_repeat_observation_is_same_process():
    from sec.process_identity import process_key
    original=process_record()
    repeated={**original,'observed_utc':'2026-11-05T00:01:00+00:00'}
    reused=process_record(start='2026-11-05T00:00:01.123456+00:00')
    assert process_key(original)==process_key(repeated)
    assert process_key(original)!=process_key(reused)


@pytest.mark.parametrize('fault',[None,'short','wrong_pid','bad_usec','failure'])
def test_actual_libproc_call_layout_and_validation(monkeypatch,fault):
    import sec.process_identity as process
    expected=process_record(pid=41,start='2026-11-05T00:00:00.999999+00:00')
    class Function:
        def __call__(self,pid,flavor,arg,buffer,size):
            assert (pid,flavor,arg,size)==(41,3,0,136)
            info=ctypes.cast(buffer,ctypes.POINTER(process._ProcBSDInfo)).contents
            info.pbi_pid=42 if fault=='wrong_pid' else 41
            info.pbi_start_tvsec=expected['start_unix_seconds']
            info.pbi_start_tvusec=1000000 if fault=='bad_usec' else 999999
            return 0 if fault=='failure' else 135 if fault=='short' else 136
    class Library:proc_pidinfo=Function()
    monkeypatch.setattr(process.sys,'platform','darwin')
    monkeypatch.setattr(process.ctypes,'CDLL',lambda *a,**kw:Library())
    monkeypatch.setattr(process.os,'getpid',lambda:41)
    monkeypatch.setattr(process,'utc_now',lambda:'2026-11-05T00:00:59+00:00')
    result=process.observe_process()
    if fault:assert result['status']=='unavailable'
    else:
        assert result==expected
        assert process.process_key(result)==(41,expected['start_unix_seconds'],999999)
