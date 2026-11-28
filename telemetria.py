"""Telemetria de energia: amostras a cada 1 s + fronteiras de fase + metadados do nó.

Só coleta dados brutos. O cálculo de energia (CCF) e carbono fica em analise_energia.py,
para que corrigir uma constante não exija treinar de novo.

Arquivos (prefixo run_<modelo>_<seed>):
    _telemetria.csv   uma linha por segundo (ver COLUNAS)
    _fases.jsonl      início e fim de cada fase, com o contador de energia do NVML
    _no.json          metadados do nó (lscpu, nvidia-smi -q, SLURM, versões)
"""
import csv
import json
import os
import platform
import socket
import subprocess
import threading
import time

import psutil
import pynvml

COLUNAS = ["t", "fase", "proc_cpu_pct", "n_vcpus_alloc", "n_processos", "proc_rss_gb", "proc_pss_gb",
           "gpu_util_pct", "gpu_mem_used_gb", "gpu_power_w", "gpu_energy_mj", "gpu_temp_c",
           "gpu_sm_clock_mhz", "node_cpu_pct", "node_mem_used_gb", "node_net_sent_b", "node_net_recv_b"]


def _cmd(*args):
    """Saída de um comando, ou None se ele não existir no nó (ex.: scontrol fora do SLURM)."""
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None


class Telemetria:
    def __init__(self, prefixo, gpu_uuid, intervalo=1.0):
        self.prefixo, self.intervalo = str(prefixo), intervalo
        pynvml.nvmlInit()
        # NVML enumera as GPUs ignorando CUDA_VISIBLE_DEVICES: localizar pelo UUID, não pelo índice
        self.gpu = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
        self.gpu_uuid = gpu_uuid
        self.proc = psutil.Process(os.getpid())
        self.cache = {}           # Process por PID: cpu_percent() precisa do mesmo objeto entre leituras
        self.fase = "setup"
        self._parar = threading.Event()
        self._fases = open(self.prefixo + "_fases.jsonl", "w")
        self._inicio_fase = None

    # ------------------------------------------------------------ leituras
    def energia_mj(self):
        """Contador de energia acumulada da GPU desde que o driver carregou (mJ)."""
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(self.gpu)

    def _processos(self):
        """Processo de treino + filhos (workers do DataLoader)."""
        try:
            atuais = [self.proc] + self.proc.children(recursive=True)
        except psutil.NoSuchProcess:
            return []
        vistos = []
        for p in atuais:
            if p.pid not in self.cache:
                self.cache[p.pid] = p
                p.cpu_percent(None)   # primeira leitura de um processo novo é sempre 0
            vistos.append(self.cache[p.pid])
        return vistos

    def _amostra(self):
        cpu = rss = pss = 0.0
        procs = self._processos()
        for p in procs:
            try:
                cpu += p.cpu_percent(None)
                m = p.memory_full_info()
                rss += m.rss
                pss += m.pss          # PSS divide páginas compartilhadas (memmap do .npy) entre os processos
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        util = pynvml.nvmlDeviceGetUtilizationRates(self.gpu)
        mem = pynvml.nvmlDeviceGetMemoryInfo(self.gpu)
        rede = psutil.net_io_counters()
        return {
            "t": time.time(), "fase": self.fase,
            "proc_cpu_pct": cpu, "n_vcpus_alloc": len(self.proc.cpu_affinity()), "n_processos": len(procs),
            "proc_rss_gb": rss / 1e9, "proc_pss_gb": pss / 1e9,
            "gpu_util_pct": util.gpu, "gpu_mem_used_gb": mem.used / 1e9,
            "gpu_power_w": pynvml.nvmlDeviceGetPowerUsage(self.gpu) / 1000,
            "gpu_energy_mj": self.energia_mj(),
            "gpu_temp_c": pynvml.nvmlDeviceGetTemperature(self.gpu, pynvml.NVML_TEMPERATURE_GPU),
            "gpu_sm_clock_mhz": pynvml.nvmlDeviceGetClockInfo(self.gpu, pynvml.NVML_CLOCK_SM),
            "node_cpu_pct": psutil.cpu_percent(None),
            "node_mem_used_gb": (psutil.virtual_memory().total - psutil.virtual_memory().available) / 1e9,
            "node_net_sent_b": rede.bytes_sent, "node_net_recv_b": rede.bytes_recv,
        }

    def _laco(self):
        with open(self.prefixo + "_telemetria.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUNAS)
            w.writeheader()
            proximo = time.perf_counter()
            while not self._parar.is_set():
                w.writerow(self._amostra())
                f.flush()
                proximo += self.intervalo     # passo fixo: não acumula o atraso da própria leitura
                self._parar.wait(max(0.0, proximo - time.perf_counter()))

    # ------------------------------------------------------------ controle
    def iniciar(self):
        psutil.cpu_percent(None)
        self._thread = threading.Thread(target=self._laco, daemon=True)
        self._thread.start()

    def marcar(self, fase, **extra):
        """Fecha a fase atual e abre `fase`. Chamar SEMPRE depois de torch.cuda.synchronize()."""
        agora, e = time.time(), self.energia_mj()
        if self._inicio_fase is not None:
            nome, t0, e0, info = self._inicio_fase
            self._fases.write(json.dumps({"fase": nome, "inicio": t0, "fim": agora, "dur_s": agora - t0,
                                          "energia_ini_mj": e0, "energia_fim_mj": e,
                                          "energia_gpu_j": (e - e0) / 1000, **info}) + "\n")
            self._fases.flush()
        self._inicio_fase = (fase, agora, e, extra) if fase else None
        self.fase = fase or "fim"

    def parar(self):
        self.marcar(None)
        self._parar.set()
        self._thread.join()
        self._fases.close()

    # ------------------------------------------------------------ metadados do nó
    def salvar_no(self, extra=None):
        import torch
        slurm = {k: v for k, v in os.environ.items() if k.startswith("SLURM_")}
        job = os.environ.get("SLURM_JOB_ID")
        no = {
            "hostname": socket.gethostname(),
            "slurm": slurm,
            "scontrol_show_job": _cmd("scontrol", "show", "job", job) if job else None,
            "lscpu": _cmd("lscpu"),
            "vcpus_no": psutil.cpu_count(logical=True),
            "vcpus_alocadas": len(self.proc.cpu_affinity()),
            "mem_total_gb": psutil.virtual_memory().total / 1e9,
            "gpu_uuid": self.gpu_uuid,
            "gpu_nome": pynvml.nvmlDeviceGetName(self.gpu),
            "gpu_limite_potencia_w": pynvml.nvmlDeviceGetEnforcedPowerLimit(self.gpu) / 1000,
            "driver": pynvml.nvmlSystemGetDriverVersion(),
            "nvidia_smi_q": _cmd("nvidia-smi", "-q", "-i", self.gpu_uuid),
            "kernel": platform.release(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "git_commit": (_cmd("git", "rev-parse", "HEAD") or "").strip() or None,
            **(extra or {}),
        }
        with open(self.prefixo + "_no.json", "w") as f:
            json.dump(no, f, indent=2)
