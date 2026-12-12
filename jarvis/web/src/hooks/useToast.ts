import { useCallback, useEffect, useRef, useState } from "react";

export type ToastKind = "info" | "ok" | "error";

export interface ToastMessage {
  id: number;
  text: string;
  kind: ToastKind;
}

export function useToast() {
  const [toast, setToast] = useState<ToastMessage | null>(null);
  const timerRef = useRef<number | null>(null);

  const notify = useCallback((text: string, kind: ToastKind = "info") => {
    setToast({ id: Date.now(), text, kind });
    if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(
      () => {
        setToast(null);
        timerRef.current = null;
      },
      kind === "error" ? 4500 : 2800,
    );
  }, []);

  useEffect(
    () => () => {
      if (timerRef.current !== null) window.clearTimeout(timerRef.current);
    },
    [],
  );

  return { toast, notify };
}
