import { useEffect, useRef } from "react";
import { Trash2 } from "lucide-react";

export function DeletePhotoDialog({ all, onCancel, onConfirm }: {
  all: boolean;
  onCancel: () => void;
  onConfirm: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const cancel = useRef<HTMLButtonElement>(null);
  const confirm = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    cancel.current?.focus();
    return () => element?.close();
  }, []);

  return (
    <dialog ref={dialog} className="delete-dialog" aria-labelledby="delete-title" aria-describedby="delete-description"
      aria-modal="true" onCancel={event => { event.preventDefault(); onCancel(); }}
      onKeyDown={event => {
        if (event.key !== "Tab") return;
        const boundary = event.shiftKey ? cancel.current : confirm.current;
        if (document.activeElement !== boundary) return;
        event.preventDefault();
        (event.shiftKey ? confirm.current : cancel.current)?.focus();
      }}>
      <span className="delete-icon"><Trash2 size={22} aria-hidden="true" /></span>
      <h2 id="delete-title">{all ? "Clear all history?" : "Delete this photo?"}</h2>
      <p id="delete-description">{all ? "All saved photos and their results will be removed from this device." :
        "It will also be removed from your scan history."}</p>
      <div className="photo-actions">
        <button type="button" ref={cancel} className="field-secondary" onClick={onCancel}>Cancel</button>
        <button type="button" ref={confirm} className="field-danger" onClick={onConfirm}>{all ? "Clear history" : "Delete"}</button>
      </div>
    </dialog>
  );
}
