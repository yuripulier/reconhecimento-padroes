# Roteiro do Vídeo — Predição de Tabagismo a partir de Bio-Sinais Clínicos (Kaggle Playground Series S3E24)

**Duração estimada:** 8 a 9 minutos (limite máximo: 10 minutos)  
**Notebook de referência:** `playground_s3e24_smoker_status.ipynb`

---

## 1. Introdução Clara e Contextualização do Dataset (~1 min 15s)

`[Tela: topo do notebook — título, introdução, tabela de variáveis e célula de configuração]`

> "Olá, professor. Meu nome é **[seu nome]**, sou aluno do mestrado na disciplina de Reconhecimento de Padrões e Inteligência Artificial, e neste vídeo vou apresentar o Jupyter Notebook desenvolvido para o desafio **Kaggle Playground Series, Temporada 3, Episódio 24**: *Binary Prediction of Smoker Status using Bio-Signals*. Todo o notebook foi organizado de forma autoexplicativa, alternando células Markdown que justificam cada decisão e células de código comentadas.
>
> O objetivo do projeto é resolver um problema de classificação binária: prever se um indivíduo é fumante ou não fumante (`smoking` igual a 1 ou 0) utilizando exclusivamente 22 sinais biométricos e exames laboratoriais de rotina — como estatura, peso, hemoglobina, pressão arterial, perfil lipídico e enzimas hepáticas. Essa solução é relevante em triagem médica e saúde preventiva porque o autorrelato de tabagismo em questionários costuma sofrer subnotificação.
>
> Esse dataset foi gerado sinteticamente a partir de uma base real de exames periódicos de saúde da Coreia do Sul (*Body Signal of Smoking*). A métrica oficial da competição é a **AUC-ROC**, que mede a capacidade do modelo de ordenar corretamente as probabilidades atribuindo escores maiores para fumantes do que para não fumantes, independentemente de um limiar fixo. Além dela, eu também acompanho Acurácia, Precisão, Recall e F1-Score.
>
> Na primeira célula de código eu fixo a semente aleatória (`SEED = 42`), defino a validação com 5 folds e 20% de hold-out e registro as versões das bibliotecas para garantir reprodutibilidade."

---

## 2. Análise Exploratória Inicial e Pré-processamento dos Dados (~1 min 45s)

`[Tela: células de carregamento, describe() e gráfico de barras do alvo]`

> "Na exploração inicial, eu carrego `train.csv` e `test.csv`, verifico que temos 159.256 registros de treino e 106.171 de teste, confirmo que as 22 variáveis coincidem exatamente e checo duplicatas.
>
> Na tabela descritiva, já aparecem dois pontos importantes para o pré-processamento: as escalas são muito heterogêneas — creatinina fica perto de 0,9 enquanto colesterol passa de 200 — e variáveis como triglicerídeos e enzimas hepáticas (`AST`, `ALT`, `Gtp`) apresentam forte assimetria positiva. No gráfico de barras da variável-alvo, vemos que as classes têm um balanceamento moderado, então não há necessidade de oversampling artificial, que poderia distorcer as probabilidades."

`[Tela: célula de preparação — renomeação, auditoria de NaNs/9.9 e divisão 80/20]`

> "No pré-processamento, primeiro eu padronizo os nomes das colunas para *snake_case* para evitar problemas com espaços e parênteses no LightGBM. A auditoria mostra zero valores `NaN` explícitos, mas identifiquei um detalhe clínico importante: o código sentinela `9.9` nas colunas de acuidade visual representa cegueira funcional, e não uma visão excelente. Eu trato isso na engenharia de features criando uma flag indicadora e substituindo `9.9` por zero na escala contínua, além de manter `SimpleImputer(strategy='median')` no pipeline linear por robustez.
>
> Em relação a variáveis categóricas, não foi necessário aplicar *one-hot encoding* porque todas as 22 variáveis do dataset já chegam codificadas numericamente — inclusive indicadores binários e ordinais como cáries dentárias, audição e proteína urinária.
>
> Quanto à normalização, eu diferenciei o tratamento por família de modelos: a Regressão Logística com regularização L2 é sensível à escala e a outliers, então ela recebe `log1p` nas variáveis assimétricas seguido de `RobustScaler`, tudo dentro de um `Pipeline` ajustado apenas no treino de cada fold para evitar *data leakage*. Já o LightGBM é baseado em árvores, cujas divisões dependem apenas da ordenação dos valores, não exigindo normalização.
>
> Por fim, como o teste do Kaggle não tem rótulos, eu separo imediatamente 20% dos dados como **Hold-out interno** (`X_holdout`) estratificado e mantenho os outros 80% (`X_dev`) para a análise exploratória supervisionada, seleção de features e validação cruzada."

---

## 3. Exploração Visual e Engenharia de Features (~1 min 30s)

`[Tela: gráficos KDE por classe, Spearman, heatmap e boxplots]`

> "Na análise exploratória visual, feita exclusivamente sobre `X_dev`, os gráficos de densidade mostram separação clara em `hemoglobin`, `height_cm`, `weight_kg`, `gtp`, `triglyceride` e `hdl`. Um insight central do dataset é que a coluna de sexo biológico não está presente; mesmo assim, a combinação de estatura, hemoglobina e creatinina captura esse padrão fisiológico latente, somado aos efeitos metabólicos diretos do tabaco.
>
> Para medir associação e colinearidade, eu escolhi a correlação de **Spearman** em vez de Pearson por ser mais adequada para variáveis assimétricas e relações monotônicas não-lineares. O heatmap confirma blocos esperados de colinearidade, como peso, cintura e estatura. Nos boxplots em escala `log1p`, observamos caudas pesadas em enzimas hepáticas e triglicerídeos; eu decidi **manter** esses outliers porque representam quadros clínicos reais de pacientes de alto risco."

`[Tela: classe BioSignalFeatureEngineer]`

> "A partir desses insights, eu implementei a classe `BioSignalFeatureEngineer` herdando de `BaseEstimator` e `TransformerMixin` do `scikit-learn`. Encapsular a engenharia de features em uma classe compatível com `Pipeline` evita vazamento de dados entre folds. Entre as variáveis criadas estão IMC, razão cintura-estatura, pressão de pulso, colesterol não-HDL, razões lipídicas e hepáticas, a interação hemoglobina-estatura e o tratamento do código `9.9` da visão."

---

## 4. Seleção de Técnicas, Validação Cruzada e Comparação de Estimadores (~2 min 30s)

`[Tela: build_logistic_pipeline e resultados da Regressão Logística]`

> "Na modelagem, eu utilizo **validação cruzada estratificada (`StratifiedKFold` com 5 folds)** sobre `X_dev`. Esse esquema garante a robustez da avaliação porque preserva a mesma proporção de fumantes e não fumantes em todas as partições e permite analisar tanto a média quanto o desvio padrão do desempenho, evitando depender de uma única divisão aleatória.
>
> Começo com um **baseline linear**, a **Regressão Logística**, por ser simples, rápida e interpretável, servindo como régua de comparação. Usando `Pipeline` e `ColumnTransformer` com imputação, `log1p` e `RobustScaler`, comparei features brutas contra features com engenharia e ajustei o parâmetro de regularização `C`. A Regressão Logística evoluiu de **0,84196** nas features brutas para **0,84620** de AUC-ROC médio com engenharia de features (`C = 10`), mostrando ganho real, mas ainda limitada por fronteiras lineares."

`[Tela: run_lgbm_cv e comparação LightGBM Default Brutas vs Eng.]`

> "Como modelo principal, escolhi o **LightGBM**, um algoritmo de *Gradient Boosted Decision Trees* baseado em histogramas, muito eficiente em bases tabulares grandes como esta (159 mil linhas) e capaz de aprender interações não-lineares complexas. Na função `run_lgbm_cv`, cada fold ajusta a engenharia de features apenas no treino, usa **early stopping** monitorando a AUC na validação para evitar sobreajuste e gera as predições *Out-of-Fold*.
>
> Já no modo padrão, o LightGBM salta para **0,86720** nas features brutas — um ganho expressivo frente ao baseline linear. Um achado interessante aqui é que, sem ajuste de hiperparâmetros, incluir as 37 features fez o LightGBM padrão cair levemente para **0,86610**, porque mais variáveis correlacionadas exigem regularização e subamostragem de colunas para evitar ruído."

`[Tela: gráfico Top 18 ganho, teste de poda, RandomizedSearchCV, tabela e boxplot]`

> "Em seguida, faço a **seleção de features** analisando a importância por ganho (*gain*) nos 5 folds e testando em validação cruzada se remover os 20% atributos de menor contribuição (7 features) melhora a AUC. Como a poda resultou em **0,86600** contra **0,86610**, mantive todas as 37 features (`SELECTED_FEATURES`).
>
> Para otimizar o equilíbrio entre viés e variância, apliquei `RandomizedSearchCV` buscando complexidade das árvores (`num_leaves`, `max_depth`, `min_child_samples`), subamostragem (`subsample`, `colsample_bytree`) e regularização L1/L2 (`reg_alpha`, `reg_lambda`). Os melhores hiperparâmetros trouxeram regularização forte (`reg_alpha = 5`, `reg_lambda = 5`, `min_child_samples = 150`, `colsample_bytree = 0,8`, `subsample = 0,9` e `num_leaves = 48`). Reavaliando nos 5 folds completos com taxa de aprendizado `0,03` e *early stopping*, o **LightGBM Ajustado** alcançou o melhor desempenho global da tabela: **AUC-ROC médio de 0,86964**, Acurácia de **78,44%** e F1-Score de **0,7667**, com a menor variância entre folds (`+/- 0,00227`), como fica visível no boxplot."

---

## 5. Avaliação no Hold-out, Visualização, SHAP e Conclusão (~2 min)

`[Tela: gráfico de limiar OOF e tabela no Hold-out]`

> "Para avaliar a generalização fora da amostra sem vazamento, eu analisei o trade-off entre Precisão, Recall e F1-Score sobre as predições **Out-of-Fold** e encontrei o limiar ótimo de F1 em **0,37**, e só então apliquei os modelos ao conjunto **Hold-out** intocado. O LightGBM Ajustado confirmou a generalização com **AUC-ROC de 0,86675** — superando a Regressão Logística (`0,84188`) e o LightGBM Default (`0,86292`) — com Acurácia de **78,29%** e F1 de **0,7659** no limiar padrão (`0,50`). Usando o limiar `0,37`, o F1-Score sobe para **0,7746** com Recall acima de **90%**, mostrando na prática o trade-off entre sensibilidade e precisão."

`[Tela: Curvas ROC, Curva de Convergência e Matrizes de Confusão]`

> "Nos gráficos de desempenho, a Curva ROC mostra a superioridade do LightGBM em toda a faixa de limiares. Ao lado, a curva de convergência entre treino e validação mostra a evolução do AUC por iteração e o ponto exato onde o *early stopping* atuou para evitar *overfitting*. Nas matrizes de confusão normalizadas, fica visível a redução de erros em comparação à Regressão Logística."

`[Tela: gráficos SHAP beeswarm e bar + tabela de análise de erros]`

> "Para interpretar *como* as variáveis influenciam o resultado, apliquei **SHAP** com `TreeExplainer` em uma amostra estratificada do Hold-out. O gráfico *beeswarm* e o gráfico de barras confirmam o valor da engenharia de features: `hemo_height_interaction` aparece em primeiro lugar de longe (impacto médio absoluto de **1,05**), seguida por `gtp`, `height_cm`, `triglyceride` e `gtp_alt_ratio`. Valores elevados de hemoglobina, estatura, `Gtp` e triglicerídeos aumentam a probabilidade predita de tabagismo, enquanto níveis mais altos de HDL reduzem essa probabilidade — totalmente coerente com a fisiologia clínica.
>
> Na tabela de análise de erros por quadrantes (`VP`, `VN`, `FP`, `FN`), notamos que os **4.293 Falsos Positivos** têm mediana de hemoglobina `15,6` e `Gtp` de `36` — ou seja, não fumantes com perfil fisiológico muito próximo ao dos fumantes —, enquanto os **2.622 Falsos Negativos** têm `Gtp` mediano de `24` e triglicerídeos de `94`, representando fumantes com exames próximos da faixa normal."

`[Tela: célula de submissão final e seção Conclusão e Próximos Passos]`

> "Por fim, retreino o LightGBM Ajustado em um ensemble de 5 folds sobre 100% do `train.csv`, atingindo **AUC-ROC Out-of-Fold de 0,87031**, e valido com `asserts` o arquivo `outputs/submission_lightgbm.csv`, cuja média predita (`0,4360`) acompanha exatamente a prevalência de `43,7%` do treino.
>
> Em resumo dos achados: primeiro, o LightGBM superou o baseline linear em mais de **2,3 pontos percentuais de AUC-ROC**, provando a importância de modelar interações não-lineares neste problema; segundo, a regularização ajustada via `RandomizedSearchCV` foi fundamental para extrair ganho real das 37 features e reduzir a variância entre folds; terceiro, o SHAP validou a relevância clínica das features engenheiradas e a análise de erros explicou exatamente onde os perfis fisiológicos se sobrepõem.
>
> Como limitações, destaco que os dados são sintéticos e não incluem a variável explícita de sexo biológico. Como próximos passos, eu exploraria um *ensemble* combinando LightGBM com CatBoost e XGBoost, o uso controlado da base real original no treino e, principalmente, a validação externa em dados clínicos reais.
>
> O notebook completo, `requirements.txt` e instruções de reprodutibilidade estão no GitHub. Muito obrigado!"

---

## Checklist Rápido Antes de Gravar
- Executar o notebook inteiro antes da gravação para exibir todos os números e gráficos na tela.
- Ajustar o zoom do VS Code/navegador entre 125% e 150% para boa leitura no YouTube.
- Conferir o tempo em uma leitura prévia (meta: 8 a 9 minutos).
