"""Durable, concurrent request reservations; unresolved attempts are never retried."""
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from .contracts import require


class Budget:
    def __init__(self,root,limits):
        self.root=Path(root);self.limits=limits
        self.root.joinpath('runtime').mkdir(parents=True,exist_ok=True)
        self.path=self.root/'runtime/budget.sqlite'
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value REAL)')
            db.execute('INSERT OR IGNORE INTO meta VALUES (?,?)',('started_unix',time.time()))
            db.execute('CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY,kind TEXT,n INTEGER,inputs INTEGER,tokens INTEGER,status TEXT,artifact TEXT,sha TEXT)')
    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=60)
        try:
            db.execute('PRAGMA synchronous=FULL')
            with db:yield db
        finally:db.close()
    def reserve(self,key,kind,inputs,n=1,max_tokens=0):
        require(kind in ['forward','generation'],'Invalid budget kind')
        require(n>0 and inputs>0 and max_tokens>=0,'Invalid reservation')
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT status,artifact,sha FROM calls WHERE id=?',(key,)).fetchone()
            if old:
                require(old[0]=='complete','Unresolved attempt may not be replayed: '+key)
                return {'artifact':old[1],'sha256':old[2]}
            start=db.execute('SELECT value FROM meta WHERE key=?',('started_unix',)).fetchone()[0]
            require(time.time()-start<self.limits['subject_walltime_hours']*3600,'Subject time budget exhausted')
            sums=dict(db.execute('SELECT kind,SUM(n) FROM calls GROUP BY kind').fetchall())
            cap=self.limits['non_generation_forward_example_ceiling' if kind=='forward' else 'subject_generation_call_ceiling']
            require(sums.get(kind,0)+n<=cap,'Call budget exhausted')
            used_i,used_t=db.execute('SELECT COALESCE(SUM(inputs),0),COALESCE(SUM(tokens),0) FROM calls').fetchone()
            require(used_i+inputs<=self.limits['total_input_token_processing_ceiling'],'Input budget exhausted')
            require(used_t+max_tokens<=self.limits['total_generated_token_ceiling'],'Generated token budget exhausted')
            db.execute('INSERT INTO calls VALUES (?,?,?,?,?,?,?,?)',(key,kind,n,inputs,max_tokens,'reserved',None,None))
        return None
    def complete(self,key,artifact,sha256,actual_inputs,actual_tokens=0):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT inputs,tokens,status FROM calls WHERE id=?',(key,)).fetchone()
            require(old is not None and old[2]=='reserved','Completion without reservation')
            require(0<actual_inputs<=old[0] and 0<=actual_tokens<=old[1],'Accounting exceeds reservation')
            db.execute('UPDATE calls SET status=?,artifact=?,sha=?,inputs=?,tokens=? WHERE id=?',('complete',str(artifact),sha256,actual_inputs,actual_tokens,key))
    def summary(self):
        with self.connect() as db:
            counts=db.execute('SELECT kind,status,SUM(n),SUM(inputs),SUM(tokens) FROM calls GROUP BY kind,status').fetchall()
            start=db.execute('SELECT value FROM meta WHERE key=?',('started_unix',)).fetchone()[0]
        return {'started_unix':start,'elapsed_hours':(time.time()-start)/3600,'counts':[dict(zip(['kind','status','calls','input_tokens','generated_tokens'],r)) for r in counts]}
