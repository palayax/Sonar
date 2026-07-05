/**
 * Structured audit logger designed for LLM debugging/troubleshooting.
 *
 * Every entry is a JSON object with:
 *   t      ISO timestamp
 *   seq    monotonic sequence number
 *   level  debug | info | warn | error
 *   event  stable dotted event name (e.g. "sonar.mic.granted")
 *   data   structured payload (numbers, small objects — never raw audio)
 *   hint   optional remediation hint for whoever (human or LLM) reads the log
 *
 * The full ring buffer can be downloaded as NDJSON or copied to the clipboard
 * so it can be pasted straight into an LLM context.
 */

const LEVELS = { debug: 0, info: 1, warn: 2, error: 3 };
const MAX_ENTRIES = 5000;

export class Logger {
  constructor() {
    this.entries = [];
    this.seq = 0;
    this.sessionId = Math.random().toString(36).slice(2, 10);
    this.listeners = [];
    this._hookGlobalErrors();
  }

  log(level, event, data = {}, hint = undefined) {
    const entry = {
      t: new Date().toISOString(),
      seq: this.seq++,
      session: this.sessionId,
      level,
      event,
      data,
    };
    if (hint) entry.hint = hint;
    this.entries.push(entry);
    if (this.entries.length > MAX_ENTRIES) this.entries.shift();
    // Mirror to devtools console at matching severity.
    const fn = level === 'error' ? console.error : level === 'warn' ? console.warn : console.log;
    fn(`[${event}]`, data, hint ?? '');
    for (const l of this.listeners) l(entry);
    return entry;
  }

  debug(event, data, hint) { return this.log('debug', event, data, hint); }
  info(event, data, hint)  { return this.log('info', event, data, hint); }
  warn(event, data, hint)  { return this.log('warn', event, data, hint); }
  error(event, data, hint) { return this.log('error', event, data, hint); }

  onEntry(fn) { this.listeners.push(fn); }

  /** Entries at or above a level, optionally filtered by substring. */
  filtered(minLevel = 'info', text = '') {
    const min = LEVELS[minLevel] ?? 1;
    const needle = text.toLowerCase();
    return this.entries.filter((e) => {
      if (LEVELS[e.level] < min) return false;
      if (!needle) return true;
      return JSON.stringify(e).toLowerCase().includes(needle);
    });
  }

  toNDJSON() {
    return this.entries.map((e) => JSON.stringify(e)).join('\n');
  }

  download() {
    const blob = new Blob([this.toNDJSON()], { type: 'application/x-ndjson' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `sonar-presence-log-${this.sessionId}.ndjson`;
    a.click();
    URL.revokeObjectURL(a.href);
    this.info('log.downloaded', { entries: this.entries.length });
  }

  async copyToClipboard() {
    await navigator.clipboard.writeText(this.toNDJSON());
    this.info('log.copied', { entries: this.entries.length });
  }

  _hookGlobalErrors() {
    window.addEventListener('error', (e) => {
      this.error('js.uncaught', { message: e.message, file: e.filename, line: e.lineno },
        'Uncaught JS exception — paste this log into an LLM session with the source files.');
    });
    window.addEventListener('unhandledrejection', (e) => {
      this.error('js.unhandledRejection', { reason: String(e.reason) },
        'Unhandled promise rejection — usually a failed async call (mic permission, webhook fetch).');
    });
  }
}

export const logger = new Logger();
