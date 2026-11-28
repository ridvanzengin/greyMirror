import type { BinaryMessage, ServerMessage } from "../api/types";

export type Incoming =
  | { msg: Exclude<ServerMessage, BinaryMessage> }
  | { msg: BinaryMessage; data: ArrayBuffer };

/**
 * Pairs the server's JSON headers with the binary frame that follows `audio` / `video_frame`
 * headers. Feed every WebSocket message in arrival order.
 */
export class MessageAssembler {
  private pending: BinaryMessage | null = null;

  feed(data: string | ArrayBuffer): Incoming | null {
    if (typeof data !== "string") {
      const header = this.pending;
      this.pending = null;
      if (!header) return null; // stray binary frame: ignore
      return { msg: header, data };
    }
    const msg = JSON.parse(data) as ServerMessage;
    if (msg.type === "audio" || msg.type === "video_frame") {
      this.pending = msg;
      return null;
    }
    return { msg };
  }
}
