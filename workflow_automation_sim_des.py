
# Discrete-Event Workflow Automation Simulation
# Pure-Python DES + pandas/matplotlib
# (Copy of the engine used in ChatGPT session)

import math, random, heapq
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np, pandas as pd, matplotlib.pyplot as plt

def exp_time(mean): return random.expovariate(1.0/mean)
def norm_time(mean, sd, min_clip=0.0): return max(min_clip, random.gauss(mean, sd))
def lognorm_time(mean, sd):
    var = sd**2; phi = (var + mean**2)**0.5
    import math as _m
    mu = _m.log(mean**2/phi); sigma = (_m.log((phi**2)/(mean**2)))**0.5
    return random.lognormvariate(mu, sigma)

@dataclass
class ResourceSpec: name: str; capacity: int
@dataclass
class TaskSpec:
    name: str; resource: str; dist: str; params: Tuple[float, ...]; parallel_group: str = ""

@dataclass
class ProcessConfig:
    name: str; interarrival_mean: float; gateway_probs: Dict[str, float]
    tasks: List[TaskSpec]; resources: List[ResourceSpec]; sla_minutes: float = 240.0
    run_minutes: float = 10*8*60; warmup_minutes: float = 8*60

ARRIVAL = "arrival"; END_SERVICE = "end_service"

@dataclass
class Entity: eid: int; t_arrival: float; next_step: str="Intake"; parallel_pending: int=0; active: bool=True
@dataclass
class Resource:
    name: str; capacity: int; in_use: int=0; queue: List[int]=field(default_factory=list)
    busy_time: float=0.0; last_change: float=0.0

class WorkflowSim:
    def __init__(self, cfg: ProcessConfig, seed: int=42):
        self.cfg = cfg; self.time = 0.0; self.event_q = []; self._seq = 0; self._eid = 0
        self.entities = {}; random.seed(seed); np.random.seed(seed)
        self.resources = {r.name: Resource(r.name, r.capacity) for r in cfg.resources}
        self.metrics = {"completed":0,"cycle_times":[],"wait_times":[],"sla_hits":0,
                        "task_service_times":{t.name:[] for t in cfg.tasks}}

    def schedule(self, t, etype, payload): self._seq+=1; heapq.heappush(self.event_q,(t,self._seq,etype,payload))
    def _advance(self, new_t):
        dt = new_t - self.time
        if dt>0:
            for r in self.resources.values(): r.busy_time += min(r.in_use, r.capacity)*dt
        self.time = new_t
    def _service_time(self, task: TaskSpec):
        return exp_time(task.params[0]) if task.dist=="exponential" else                norm_time(task.params[0], task.params[1], 0.01) if task.dist=="normal" else                lognorm_time(task.params[0], task.params[1])
    def _next_task(self, name): return next(t for t in self.cfg.tasks if t.name==name)

    def start(self):
        self.schedule(0.0, ARRIVAL, {})
        while self.event_q and self.time < self.cfg.run_minutes:
            t,_,etype,payload = heapq.heappop(self.event_q); self._advance(t)
            if etype==ARRIVAL: self._handle_arrival()
            elif etype==END_SERVICE: self._handle_end_service(payload)

    def _handle_arrival(self):
        self._eid += 1; e = Entity(self._eid, self.time); self.entities[e.eid]=e
        self._enqueue(e.eid, "Intake")
        iat = exp_time(self.cfg.interarrival_mean)
        if self.time + iat < self.cfg.run_minutes: self.schedule(self.time+iat, ARRIVAL, {})

    def _enqueue(self, eid, task_name):
        task = self._next_task(task_name); res = self.resources[task.resource]
        wait_start = self.time; res.queue.append((eid, wait_start))
        self._try_start(task, res)

    def _try_start(self, task, res):
        while res.queue and res.in_use < res.capacity:
            eid, wait_start = res.queue.pop(0); res.in_use += 1
            st = self._service_time(task); self.metrics["task_service_times"][task.name].append(st)
            self.metrics["wait_times"].append(self.time - wait_start)
            self.schedule(self.time + st, END_SERVICE, {"eid": eid, "task": task.name, "resource": res.name})

    def _handle_end_service(self, payload):
        eid, task_name, res_name = payload["eid"], payload["task"], payload["resource"]
        res = self.resources[res_name]; res.in_use -= 1
        e = self.entities[eid]
        if task_name=="Intake": self._enqueue(eid, "Validation")
        elif task_name=="Validation":
            st = random.random() < self.cfg.gateway_probs.get("straight_through", 0.6)
            (self._enqueue(eid, "Manual Review") if not st else self._enter_parallel(eid))
        elif task_name=="Manual Review": self._enter_parallel(eid)
        elif task_name in ("Payment","Fulfillment"):
            e.parallel_pending -= 1
            if e.parallel_pending==0: self._enqueue(eid, "Close Case")
        elif task_name=="Close Case":
            e.active=False; cycle = self.time - e.t_arrival; self.metrics["cycle_times"].append(cycle)
            self.metrics["completed"] += 1
            if cycle <= self.cfg.sla_minutes: self.metrics["sla_hits"] += 1
        for t in [t for t in self.cfg.tasks if t.resource==res_name]: self._try_start(t, res)

    def _enter_parallel(self, eid):
        e = self.entities[eid]; e.parallel_pending = 2
        self._enqueue(eid, "Payment"); self._enqueue(eid, "Fulfillment")

def baseline_config():
    return ProcessConfig(
        name="Baseline", interarrival_mean=12.0, gateway_probs={"straight_through":0.6},
        tasks=[TaskSpec("Intake","Agent","exponential",(6.0,)),
               TaskSpec("Validation","Agent","lognormal",(10.0,4.0)),
               TaskSpec("Manual Review","Senior","normal",(20.0,6.0)),
               TaskSpec("Payment","Agent","exponential",(8.0,)),
               TaskSpec("Fulfillment","Warehouse","normal",(25.0,8.0)),
               TaskSpec("Close Case","Agent","exponential",(4.0,))],
        resources=[ResourceSpec("Agent",3), ResourceSpec("Senior",1), ResourceSpec("Warehouse",2)],
        sla_minutes=240.0)

def automation_config():
    return ProcessConfig(
        name="Automation", interarrival_mean=12.0, gateway_probs={"straight_through":0.8},
        tasks=[TaskSpec("Intake","Agent","exponential",(5.0,)),
               TaskSpec("Validation","Bot","normal",(4.0,1.0)),
               TaskSpec("Manual Review","Senior","normal",(18.0,5.0)),
               TaskSpec("Payment","Agent","exponential",(7.0,)),
               TaskSpec("Fulfillment","Warehouse","normal",(22.0,6.0)),
               TaskSpec("Close Case","Agent","exponential",(3.0,))],
        resources=[ResourceSpec("Agent",3), ResourceSpec("Senior",1), ResourceSpec("Warehouse",2), ResourceSpec("Bot",2)],
        sla_minutes=240.0)

def run_once(cfg: ProcessConfig, seed=42):
    sim = WorkflowSim(cfg, seed); sim.start()
    ct = sim.metrics["cycle_times"]; thr = sim.metrics["completed"]/(cfg.run_minutes/60.0)
    import numpy as _np
    return {
        "completed": sim.metrics["completed"],
        "throughput_per_hour": thr,
        "avg_cycle_time_min": float(_np.mean(ct)) if ct else float('nan'),
        "p90_cycle_time_min": float(_np.percentile(ct,90)) if ct else float('nan'),
        "sla_pct": 100.0*sim.metrics["sla_hits"]/max(1,sim.metrics["completed"]),
        "avg_wait_time_min": float(_np.mean(sim.metrics["wait_times"])) if sim.metrics["wait_times"] else float('nan'),
        "utilization": {rn: (r.busy_time/(r.capacity*cfg.run_minutes)) for rn,r in sim.resources.items()},
        "cycle_times": ct
    }
