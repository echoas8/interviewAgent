PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS knowledge (
  id TEXT PRIMARY KEY,
  dimension TEXT NOT NULL,
  dimension_label TEXT NOT NULL,
  question TEXT NOT NULL,
  source TEXT,
  novice_answer TEXT NOT NULL,
  expert_answer TEXT NOT NULL,
  gap_analysis TEXT NOT NULL,
  keywords TEXT NOT NULL,           -- JSON array
  embedding BLOB,                   -- float32 vector serialized as bytes
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

-- FTS5 全文索引。
-- id 只用于回表，不参与全文检索，所以设为 UNINDEXED。
--
-- trigram 同时支持英文与中文子串匹配，避免 unicode61 把连续中文整句视为
-- 单个 token，导致“记忆系统”等短语无法命中更长的问题文本。
CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
  id UNINDEXED,
  question,
  expert_answer,
  keywords,
  content='knowledge',
  content_rowid='rowid',
  tokenize='trigram'
);

-- INSERT 同步 FTS
CREATE TRIGGER IF NOT EXISTS knowledge_ai
AFTER INSERT ON knowledge
BEGIN
  INSERT INTO knowledge_fts(rowid, id, question, expert_answer, keywords)
  VALUES (
    new.rowid,
    new.id,
    new.question,
    new.expert_answer,
    new.keywords
  );
END;

-- DELETE 同步 FTS
CREATE TRIGGER IF NOT EXISTS knowledge_ad
AFTER DELETE ON knowledge
BEGIN
  INSERT INTO knowledge_fts(
    knowledge_fts,
    rowid,
    id,
    question,
    expert_answer,
    keywords
  )
  VALUES (
    'delete',
    old.rowid,
    old.id,
    old.question,
    old.expert_answer,
    old.keywords
  );
END;

-- UPDATE 同步 FTS
CREATE TRIGGER IF NOT EXISTS knowledge_au
AFTER UPDATE ON knowledge
BEGIN
  INSERT INTO knowledge_fts(
    knowledge_fts,
    rowid,
    id,
    question,
    expert_answer,
    keywords
  )
  VALUES (
    'delete',
    old.rowid,
    old.id,
    old.question,
    old.expert_answer,
    old.keywords
  );

  INSERT INTO knowledge_fts(rowid, id, question, expert_answer, keywords)
  VALUES (
    new.rowid,
    new.id,
    new.question,
    new.expert_answer,
    new.keywords
  );
END;

-- 旧版本使用 AFTER UPDATE 再次更新 updated_at，会和 FTS UPDATE 触发器形成
-- 嵌套更新并损坏外部内容索引。时间戳现在由 store.py 的 UPSERT 直接维护。
DROP TRIGGER IF EXISTS knowledge_touch_updated_at;

-- 维度过滤索引
CREATE INDEX IF NOT EXISTS idx_knowledge_dimension
ON knowledge(dimension);

-- 来源过滤索引，可选但常用
CREATE INDEX IF NOT EXISTS idx_knowledge_source
ON knowledge(source);

-- 创建时间索引，方便后续导入/调试/增量处理
CREATE INDEX IF NOT EXISTS idx_knowledge_created_at
ON knowledge(created_at);
