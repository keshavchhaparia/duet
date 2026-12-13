// The component as the server sends it to our pages: an activity's content.view (duet/flows/a2ui.py view()).
// Labels arrive as they read; a link arrives only if it is a web address.

export type Option = { value: string; label: string };

export type Field = {
  id: string;
  name: string;
  type: "text" | "number" | "boolean" | "enum" | string;
  options: Option[];   // an enum's options, or yes and no; empty for typed answers
};

export type View = {
  surface: string;     // the A2UI surface id the answer is sent back with
  id: string;
  kind: "buttons" | "date" | "form" | "card" | "link";
  title: string;
  text: string;
  url: string;
  options: Option[];
  fields: Field[];
  chosen: Record<string, unknown> | null;   // answered: what was submitted
  closed: boolean;                          // the conversation moved on before it was answered
};

export type Values = Record<string, string>;

// What a component gets from its frame: send an answer, and whether it can be touched now.
export type Props = { view: View; submit: (values: Values) => void; busy: boolean };
