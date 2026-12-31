# MAINTiDOC — Étape 3 (L3.1) Workflow LangGraph & MCP

## Graphe d'états et de transitions

Le workflow d'assistance aux tickets de maintenance ([ticket_workflow.py](../backend/agents/ticket_workflow.py)) est implémenté avec **LangGraph** (`StateGraph` + `MemorySaver` + `interrupt_before=["execute_create_ticket"]`).

```mermaid
flowchart TD
    S([START]) --> N1[authorize_and_fetch_context<br/>MCP: get_equipment_history & get_open_tickets]
    N1 --> N2[draft_ticket<br/>Génération du brouillon + content_hash SHA-256]
    N2 --> I{{"INTERRUPT<br/>Approbation humaine explicite"}}
    I -->|Approuver<br/>user_id + content_hash exact| T[Émission approval_token HMAC-SHA256]
    T --> N3[execute_create_ticket<br/>MCP: create_ticket + idempotence]
    I -->|Annuler| C[execute_create_ticket<br/>status = cancelled, aucun appel create_ticket]
    N3 --> E([END])
    C --> E
```

## Garanties de sécurité et d'idempotence (L3.3 & L3.5)

1. **Contrôle d'accès côté serveur (RBAC)** — [security.py](../backend/mcp/security.py) :
   - `viewer` : lecture seule (`get_equipment_history`, `get_open_tickets`). Toute tentative de brouillon ou de création est bloquée (`403` / `AuthorizationError`).
   - `technician`, `supervisor`, `admin` : lecture, génération de brouillons et approbation/création de tickets.
2. **Interruption obligatoire avant création (Human-in-the-Loop)** :
   - `propose_ticket_draft()` s'arrête systématiquement avant `execute_create_ticket` (`status = "awaiting_approval"`). Aucun ticket n'est créé automatiquement.
3. **Jeton d'approbation lié au contenu exact et à l'utilisateur** :
   - `approval_token` est signé par **HMAC-SHA256** sur `(draft_id, user_id, equipment_id, content_hash, exp)`.
   - Toute modification du titre, de la description ou de l'équipement après approbation, ou toute réutilisation du jeton par un autre utilisateur, est rejetée par le serveur MCP.
4. **Idempotence anti-doublons** :
   - La table SQLite `tickets` impose `UNIQUE(idempotency_key)` sur `SHA-256(user_id, draft_id, equipment_id, title, description)`. Une double soumission retourne le ticket existant (`idempotent_replay: true`) sans créer de doublon.
