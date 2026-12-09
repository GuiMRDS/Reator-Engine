# Reator Engine

Motor de inferência para modelos **MoE (Mixture of Experts)** grandes em pouca memória. Os Experts ficam no disco e vêm sob demanda; um **Grafo de ligações** entre Experts prevê quais blocos serão usados a seguir e os busca antes, para a leitura do disco acontecer enquanto o processador calcula.

Inspirado no [kimi-k3-in-c](https://github.com/FareedKhan-dev/kimi-k3-in-c) (Apache-2.0), que roda o Kimi K3 em 8 GB de RAM, mas espera o disco a cada passo.

## Estado

**Fase 1: pesquisa e medição.** Ainda não há motor. A fase responde, com dados, se prever os próximos Experts por um Grafo de ligações reduz a leitura do disco o bastante para valer a pena construir o motor. O plano e as decisões estão em [`docs/PLANO-fase-1.md`](docs/PLANO-fase-1.md).

| Fase | O que entrega |
|---|---|
| 1. Estudo, traces e simulador | Decisão, com dados, sobre o Grafo de ligações |
| 2. Cache e pré-carregamento no motor | Motor só CPU com a política escolhida na fase 1 |
| 3. Perfis de conhecimento | Aquecer os Experts de cada tipo de tarefa |
| 4. Integração com o Reator | O motor como um novo Runtime no Reator LLM Local |

## Rodar os testes

Requer [uv](https://docs.astral.sh/uv/). Em PowerShell:

```powershell
$env:UV_CACHE_DIR = "D:\reator-engine-data\uv-cache"
uv sync
uv run ruff check
uv run pytest
```

## Licença

Apache-2.0, a mesma do kimi-k3-in-c. Veja [`LICENSE`](LICENSE) e [`NOTICE`](NOTICE); arquivos copiados ou modificados do kimi-k3-in-c dizem isso no topo.
