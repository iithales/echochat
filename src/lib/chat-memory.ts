export type TurnStatus = "pending" | "complete" | "interrupted" | "failed" | "truncated";
export interface ChatTurn {
    id: number;
    sessionId: number;
    question: string;
    answer: string;
    status: TurnStatus;
    createdAt: number;
}
export interface ChatSession { id: number; title: string; createdAt: number; updatedAt: number }
export interface TurnPage { turns: ChatTurn[]; hasOlder: boolean }
export interface ChatSnapshot extends TurnPage {
    sessions: ChatSession[];
    sessionId: number;
    retentionSeconds: number;
}

export const RECENT_TURN_LIMIT = 50;

// The current session cache is bounded. Older records are fetched separately
// for browsing and never become the model's unbounded memory.
export class ChatMemory {
    sessionId = 0;
    retentionSeconds = 3 * 86400;
    turns: ChatTurn[] = [];

    replace(snapshot: ChatSnapshot, now = Date.now()) {
        this.sessionId = snapshot.sessionId;
        this.retentionSeconds = snapshot.retentionSeconds;
        this.turns = snapshot.turns.filter(turn => turn.sessionId === this.sessionId)
            .slice(-RECENT_TURN_LIMIT);
        this.prune(now);
    }

    prune(now = Date.now()) {
        const cutoff = now - this.retentionSeconds * 1000;
        this.turns = this.turns.filter(turn => turn.createdAt > cutoff);
    }

    completed(now = Date.now()) {
        this.prune(now);
        return this.turns.filter(turn => turn.status === "complete");
    }
}

export function retentionSeconds(days: number, hours: number, minutes: number): number {
    if (![days, hours, minutes].every(value => Number.isSafeInteger(value) && value >= 0)) {
        throw new Error("请填写非负整数的天、小时和分钟");
    }
    const total = days * 86400 + hours * 3600 + minutes * 60;
    if (!Number.isSafeInteger(total) || total < 60 || total > 3650 * 86400) {
        throw new Error("保留时长必须在 1 分钟到 3650 天之间");
    }
    return total;
}
