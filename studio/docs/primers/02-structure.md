# Same values, different relationships

**Learn:** distinguish a change in display order from a change in the facts stored by a table.

In the [interactive lab](lab.html#relationships), four synthetic orders have named columns for customer, item, and quantity. Reordering whole rows keeps each customer's item and quantity together. Reordering columns together with their names also preserves the records. Row order can matter in explicitly ordered or time-series tasks; here the table is treated as an unordered relation with stable column identities.

Moving only item values can change who ordered what. Every column still contains the same collection of values, including duplicates, but their associations have changed.

```mermaid
flowchart TD
  T[Original order table] --> R[Move whole rows]
  T --> S[Move item values independently]
  R --> Same[Same records and associations]
  S --> Marginals[Same column value collections]
  Marginals --> Changed[Possibly different records and associations]
  Changed --> Query[Some query answers may change]
```

**Diagram in words:** whole rows move facts together; moving just one column's values can reassign those facts. A shuffle can also be a no-op or leave the relation unchanged, so inspect the realized change rather than assuming every shuffle breaks structure.

The lab's fixed item shuffle changes Ben's lamp-order count from zero to one. Asha's lamp count remains one even though the relation changed. That second case matters: one unchanged query result does not prove that every query would return the same answer.

An exact comparison of typed records, respecting duplicates and column identities, can determine whether these bounded relations are equal. That is a useful baseline. Comparing embeddings asks a different question: how does a particular learned representation respond to a stated transformation? Embeddings are not necessary to solve pure relational equality.

**Misconception:** “If the values are unchanged, the information is unchanged.” Relationships among the values are information too. Conversely, “the model noticed this shuffle” does not imply it can detect every integrity error.

**Check your understanding:** reorder a small inventory table, then swap two quantities between products. Which transformation definitely preserves whole records? Can a query about a third product distinguish the tables?

**Go deeper:** in an anchor/positive/negative experiment, compare the original with a benign reorder and a verified relationship change. Inspect within-model triplet margins, ties, failures, exact equality, and a deterministic query witness separately. Freeze the sample before reordering; otherwise different observed rows can confound the comparison.

Continue to [Find the right data](../../scenarios/grounded-analytics/brief.md), with its [expert investigation](../../scenarios/grounded-analytics/brief.md#expert-path--inspect-the-same-run).
