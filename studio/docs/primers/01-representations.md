# What is a representation?

**Learn:** identify what is represented, what information the model sees, and what a representation can help a task do.

A table stores facts in named columns and rows. A learned **embedding** turns a table or part of it into a list of numbers. Those numbers can help compare objects or serve as input to another model. What is retained depends on the model, its training, and the input it actually receives.

Consider a small order table:

| Customer | Item | Quantity |
| --- | --- | ---: |
| Asha | lamp | 1 |
| Ben | chair | 2 |
| Asha | chair | 1 |
| Cora | lamp | 3 |

| Level | Object in this example | Possible question |
| --- | --- | --- |
| Cell | `lamp` in Asha's first order | Which stored value matches a phrase? |
| Row | Asha, lamp, 1 | Which record describes the same order or entity? |
| Column | Item: lamp, chair, chair, lamp | Which attribute describes the requested concept? |
| Table | All four orders and their named columns | Which table is relevant to an information need? |

The task defines what counts as relevant; these are not four interchangeable search spaces. A cell representation may include its row or column context, and a row representation may include headers. The level names the output object, not a guarantee that the encoder uses only that object's values.

```mermaid
flowchart LR
  Data[Source table] --> Input[Selected records and headers]
  Input --> Prep[Serialization or structural encoding]
  Prep --> Model[Encoder]
  Model --> Vector[Learned numerical representation]
  Vector --> Rank[Compare eligible candidates]
  Vector --> Predict[Input to a fitted predictor]
```

**Diagram in words:** select and prepare actual table content, encode it into numbers, then use those numbers for a declared comparison or prediction task. The full source table and the model-visible input can differ because of sampling or truncation.

Try the [lab's representation selector](lab.html#representations). Its displayed vector is explicitly schematic, not a result from an encoder.

**Misconception:** “An embedding is a complete understanding of the table.” It is a task-dependent representation. A high similarity score does not prove identity, correctness, or preserved relationships. It is not automatically a probability. Two numbers from different model spaces are not directly comparable just because both are called similarity.

**Check your understanding:** if the model receives only the first ten rows, can a fact present only in row eleven affect that run? What should the evidence drawer show?

**Go deeper:** inspect actual serialized/tokenized inputs, sample IDs, header handling, truncation, query/candidate alignment, and the recipe revision. See the [shared architecture](../architecture.md) or continue to [relationships](02-structure.md).
