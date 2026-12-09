export type Source = { id:string; chunkId?:string; title:string; law:string; article:string; excerpt:string; status:string; retrieval?:{vector_rank?:number|null;bm25_rank?:number|null;retrieved_by?:('vector'|'bm25')[];rrf_score?:number} };
export type RetrievalInfo = { strategy:'hybrid'|'vector'|'bm25'|'none'; methods_used:('vector'|'bm25')[]; vector_chunks:number; bm25_chunks:number; overlapping_chunks:number };
export type Message = { id:string; role:'user'|'assistant'; content:string; sources?:Source[]; retrieval?:RetrievalInfo; feedback?:'up'|'down' };
export type Conversation = { id:string; title:string; messages:Message[]; saved?:boolean };
