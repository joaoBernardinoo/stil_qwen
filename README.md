# Classificação de Estilos de Escrita em Artigos Científicos por Destilação de Modelo Tutor e Ajuste Fino LoRA em Qwen3.5-2B

**Autores:**
- Robson Santos Sousa
- João Paulo Gomes Bernardino
- Danilo Franco Marinho
- Amanda Vilas Boas Oliveira

**Instituição:** Universidade Federal da Bahia (UFBA) — Salvador, BA — Brasil  
**Disciplina:** PGCOMP/IC0058 — Tópicos em Banco de Dados II (2026.2) — **Prática 5**

---

## Contexto
Este repositório reúne o código, o corpus anotado e os resultados experimentais da **Prática 5**, inserida em uma trajetória evolutiva sobre o mesmo corpus de 16 artigos científicos do **STIL 2019** (10 em português e 6 em inglês):
- **Prática 1**: extração, limpeza, processamento linguístico e estruturação em JSON dos 16 artigos.
- **Práticas 2 e 3**: explorações iniciais com modelos probabilísticos de n-gramas e representações vetoriais Word2Vec Skip-gram.
- **Prática 4**: classificação dos três estilos de escrita (`ACADEMICO`, `NARRATIVO`, `DESCRITIVO`) com **BERTimbau** a partir de rotulação por heurísticas linguísticas — que produziu um desbalanceamento extremo (**1.200** sentenças acadêmicas — 86,2%, **149** descritivas — 10,7%, e apenas **43** narrativas — 3,1%), comprometendo o aprendizado das classes minoritárias.
- **Prática 5 (este repositório)**: substituição das heurísticas por anotação direta via modelo tutor (**Gemini 4 Neon**) e fine-tuning supervisionado (SFT + LoRA/QLoRA) do **Qwen/Qwen3.5-2B**, avaliado localmente via **Ollama** nos cenários *zero-shot*, *few-shot*, fine-tuning desbalanceado e fine-tuning balanceado.

## Conteúdo do repositório
- `corpus_anotado_gemini/`: 1.761 sentenças anotadas (`train.jsonl`: 1.100, `val.jsonl`: 361, `test.jsonl`: 300) com divisão por artigo sem vazamento.
- `Prática 5.ipynb`: Jupyter Notebook pronto com os outputs reais e gráficos da execução.
- `pipeline_estilos_stil.py`: script executável via CLI (mesmo código do notebook, com marcadores `# %%`).
- `resultados_stil_tutor/`: métricas finais (`metrics.csv`, `per_class.csv`, `per_language.csv`, `balance_impact.csv`), logs de treino e gráficos comparativos.

## Execução rápida
Não é necessário baixar o corpus manualmente: se `corpus_anotado_gemini/` não existir localmente, `Prática 5.ipynb` e `pipeline_estilos_stil.py` criam a pasta e baixam `train.jsonl`, `val.jsonl` e `test.jsonl` automaticamente via link **RAW** deste repositório.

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
