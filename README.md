# Chat AI

Aplicacao de chat em `Streamlit` integrada ao `OpenAI Agents SDK`, usando a `Responses API` em um endpoint compativel com OpenAI hospedado na OCI. O projeto renderiza respostas em streaming, preserva o historico da conversa com `Sessions` nativas do SDK e aplica um guardrail nativo de entrada para detectar risco de churn antes de responder.

## O que o codigo faz

- `app.py` cria a interface estilo chat, restaura o historico visual a partir da memoria da `Session` do agente e exibe erros/avisos no fluxo da conversa.
- `agent.py` monta o cliente OpenAI compativel com OCI, configura os agentes sobre a `Responses API`, usa `SQLiteSession` do SDK para memoria da conversa, roda o guardrail de churn, reconstrui o transcript salvo na sessao e entrega respostas curtas em streaming para a UI.
- `agent.py` tambem deduplica mensagens consecutivas iguais ao reconstruir o historico da `Session`, evitando repeticoes acidentais quando o provider persistir payload cru e payload normalizado do mesmo turno.
- `.env` concentra a configuracao do endpoint e da autenticacao.

## Pre-requisitos

- Python `3.11+`
- `uv` instalado
- Acesso a um endpoint compativel com OpenAI na OCI
- Um modelo liberado nesse endpoint
- `OCI_API_KEY`
- `OCI_BASE_URL`
- `OCI_MODEL_ID`

## Configuracao

1. Crie o arquivo de ambiente a partir do exemplo:

```bash
cp .env.example .env
```

2. Preencha a configuracao:

```env
OCI_API_KEY=seu-token-aqui
OCI_BASE_URL=https://inference.generativeai.us-chicago-1.oci.oraclecloud.com/20231130/actions/v1
OCI_MODEL_ID=openai.gpt-5.4
```

## Como rodar

1. Instale as dependencias:

```bash
uv sync
```

2. Inicie a aplicacao:

```bash
uv run streamlit run app.py
```

3. Abra o endereco exibido pelo Streamlit no navegador.

## Fluxo da aplicacao

1. O `Streamlit` recebe a mensagem do usuario.
2. O app envia apenas a nova mensagem e o SDK recupera o contexto pela `Session` da conversa.
3. O agente principal executa um guardrail de entrada para classificar risco de churn.
4. Se o guardrail bloquear, a UI recarrega o historico salvo na `Session`, descarta qualquer resposta parcial visivel naquele turno e mostra o aviso na sequencia das mensagens do chat.
5. Se a entrada passar, a resposta do modelo chega em streaming e e renderizada incrementalmente no chat.
6. Ao atualizar a pagina, o `Streamlit` reaproveita a sessao ativa e reconstrui o historico a partir da memoria do agente, sem usar query string.

## Persistencia da conversa

- O id da sessao ativa da UI fica salvo em `.streamlit/ui_chat_state/active_session.json`.
- O historico conversacional do agente fica salvo pelo `SQLiteSession` em `data/agents_sdk_sessions.db`.
- Se existir um banco legado em `.streamlit/agents_sdk_sessions.db`, o app migra esse arquivo automaticamente no primeiro acesso.
- Recarregar a pagina nao perde a conversa atual.
- Limpar a conversa remove a memoria da sessao anterior e cria uma sessao nova.

## Guardrail de churn

- O guardrail e um `input_guardrail` nativo do Agents SDK.
- Ele recebe a entrada atual e retorna structured output com:
  - `is_churn_risk`
  - `reasoning`
- O modelo decide diretamente se existe risco atual de cancelamento.
- O app passa ao guardrail o contexto recente da sessao para que o modelo possa explicar o motivo do cancelamento quando houver sinal suficiente na conversa.
- Nao ha heuristica local para reclassificar churn, detectar cancelamento por palavra-chave ou reescrever o `reasoning` do modelo.
- Se o guardrail bloquear, o Streamlit mostra o alerta com o `reasoning` devolvido pelo proprio modelo.

## Variaveis de ambiente

| Variavel | Obrigatoria | Descricao |
| --- | --- | --- |
| `OCI_API_KEY` | Sim | Token usado como `Bearer` |
| `OCI_BASE_URL` | Sim | Base URL compativel com a API OpenAI |
| `OCI_MODEL_ID` | Sim | ID do modelo usado pelo agente |

## Problemas comuns

### `Variaveis ausentes`

Confira se o `.env` esta no diretorio raiz e se as variaveis obrigatorias foram preenchidas.

### `Falha de autorizacao (401/403)`

- confirme se a `OCI_API_KEY` esta valida
- valide se o `OCI_BASE_URL` aponta para o endpoint certo e inclui `/20231130/actions/v1`

### Nenhuma resposta aparece

- confirme se o modelo em `OCI_MODEL_ID` existe nesse endpoint
- valide se a conta tem permissao para inferencia nesse modelo
- revise logs do terminal onde o Streamlit foi iniciado

### Muito lento ou com pausas longas

- o runtime usa os defaults nativos do SDK e do cliente OpenAI compativel
- a sessao do SDK preserva o historico da conversa automaticamente
- o mesmo `OCI_MODEL_ID` e usado no guardrail e no chat
- o chat foi calibrado para responder de forma curta e objetiva
- acompanhe os logs `[GUARDRAIL] ...` e `[CHAT] ...`

## Desenvolvimento

Checagens uteis:

```bash
uv run python -m py_compile agent.py app.py
uv run python -m unittest discover -s tests -v
```

Smoke tests reais contra a API:

```bash
RUN_LIVE_AGENT_TESTS=1 uv run python -m unittest tests.test_agent_live -v
```

Cobertura local principal:

```bash
uv run python -m unittest tests.test_agent_unit tests.test_app_unit -v
```

O que os testes cobrem:

- configuracao obrigatoria e reutilizacao do runtime
- guardrail sync e async
- guardrail com contexto recente da sessao
- streaming incremental, fallback por `final_output` e fechamento de sessao
- erros de autenticacao, rate limit, conexao e status HTTP do runtime
- persistencia e reidratacao da sessao na UI
- limpeza do chat, toast e ordenacao do historico
- smoke real do guardrail, do streaming e de dois turnos na mesma sessao

## Observacoes de seguranca

- O arquivo `.env` foi adicionado ao `.gitignore` para evitar commit acidental de segredo.
- Se alguma chave real ja foi versionada ou compartilhada, a acao correta e rotacionar essa credencial.
