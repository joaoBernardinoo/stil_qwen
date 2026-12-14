# stil_qwen — Classificação de Estilo de Escrita (STIL 2019) com Qwen 3.5 2B via Ollama

Repositório da **Prática 5** da disciplina **PGCOMP/IC0058 — Tópicos em Banco de Dados II (UFBA, 2026.2)**: destilação e fine-tuning supervisionado (SFT + LoRA/QLoRA) do modelo **Qwen/Qwen3.5-2B** para classificação de estilo de escrita científica (`ACADEMICO`, `NARRATIVO`, `DESCRITIVO`) a partir de sentenças do corpus **STIL 2019** anotadas pelo modelo tutor **Gemini 4 Neon**.

## Conteúdo do repositório
- `corpus_anotado_gemini/`: 1.761 sentenças anotadas (`train.jsonl`: 1.100, `val.jsonl`: 361, `test.jsonl`: 300) com divisão por artigo (16 artigos do STIL 2019, 10 em português e 6 em inglês).
- `Prática 5.ipynb`: Jupyter Notebook pronto com os outputs e gráficos da execução.
- `pipeline_estilos_stil.py`: script executável via CLI (mesmo código do notebook, com marcadores `# %%`).
- `resultados_stil_tutor/`: métricas finais (`metrics.csv`, `per_class.csv`, `per_language.csv`, `balance_impact.csv`), logs de treino e gráficos comparativos.

## Execução rápida
Não é necessário baixar o corpus manualmente: ao executar `Prática 5.ipynb` ou `pipeline_estilos_stil.py`, se `corpus_anotado_gemini/` não existir localmente, os arquivos `train.jsonl`, `val.jsonl` e `test.jsonl` são baixados automaticamente via link **RAW** deste repositório.

```bash
pip install -r requirements.txt
python pipeline_estilos_stil.py --stage all
```

## Resultados principais (teste, n = 300)
| Experimento | Acurácia | Precisão Macro | Revocação Macro | F1-Macro |
| :--- | :---: | :---: | :---: | :---: |
| `E1_zero_shot` | 35,33% | 59,68% | 36,00% | 0,2189 |
| `E2_few_shot` | 38,33% | 59,53% | 39,38% | 0,2769 |
| `E3_unbalanced` | 81,67% | 84,47% | 77,45% | 0,7962 |
| `E4_balanced` | **83,33%** | 83,33% | **81,23%** | **0,8208** |
