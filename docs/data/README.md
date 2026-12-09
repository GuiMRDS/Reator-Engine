# Dados

Toda afirmação de desempenho nos documentos vem de um arquivo desta pasta. Cada medição traz:

- o **comando exato** que a gerou (e o commit do repositório);
- a **máquina** (a de referência está no `AGENTS.md`; qualquer outra é dita);
- o **modelo** (arquivo, quantização, SHA-256) e o **orçamento**, quando houver;
- o resultado bruto (CSV ou JSON), nunca só um número resumido.

| Pasta | Conteúdo |
|---|---|
| `prompts/` | Os prompts rotulados por tipo de tarefa, um `.jsonl` por tipo. |
| `traces/` | Manifesto dos Traces: modelo, commit do llama.cpp, opções, SHA-256 e tamanho. Os arquivos `.rtrace` ficam em `D:\reator-engine-data\traces\`, fora do git. |
| `disco/` | Medições de leitura do NVMe e do SSD SATA. |
| `calculo/` | Tempo de cálculo (`llama-bench`) e a linha de referência do llama.cpp com mmap. |
| `simulacoes/` | Saídas do Simulador (CSV) e o comando de cada varredura. |

Suposições que não são medições (por exemplo, a velocidade de um HD, que esta máquina não tem) ficam marcadas como **suposição** no próprio arquivo e no relatório.
