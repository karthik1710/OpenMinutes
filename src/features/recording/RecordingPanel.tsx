import { useEffect, useRef, useState } from "react";
import * as api from "../../services/api";
import { timecode } from "../../services/format";
import { useRecorder } from "../../hooks/useRecorder";
import { useProcessingStatus } from "../../hooks/useProcessingStatus";
import { Card, LevelMeter, Notice, Spinner, StageChecklist } from "../../components/ui";
import type { MeetingLanguage, ModelStatus } from "../../types";
import { LanguageField } from "./LanguageField";
import { SpeakerCountField } from "./SpeakerCountField";

interface Props {
  onOpenMeeting: (id: string) => void;
  setupReady: boolean;
  missingModels: ModelStatus[];
  /** Back to the first-run setup screen, for someone who skipped it. */
  onOpenSetup: () => void;
  /** The last meeting deleted elsewhere, so its processing card is dropped. */
  deletedMeetingId: string | null;
}

/** Sentinel for "whatever Windows considers default", which Rust spells `null`. */
const DEFAULT_DEVICE = "__default__";

/**
 * The main screen: start a meeting, watch it record, watch it process.
 *
 * The meeting row is created *before* the first sample is captured, so the
 * audio always has a folder to land in and no failure after that point can
 * leave a recording without a meeting to recover it from.
 */
export function RecordingPanel({
  onOpenMeeting,
  setupReady,
  missingModels,
  onOpenSetup,
  deletedMeetingId,
}: Props) {
  const recorder = useRecorder();
  const [title, setTitle] = useState("");
  const [notes, setNotes] = useState("");
  const [selectedDevice, setSelectedDevice] = useState(DEFAULT_DEVICE);
  // The next meeting's speaker-count hint, and the one the meeting being
  // processed was started with — kept apart so a retry reuses the latter even
  // after the field has been reset for the next meeting.
  const [speakers, setSpeakers] = useState<number | null>(null);
  const [activeSpeakers, setActiveSpeakers] = useState<number | null>(null);
  // Kept from one meeting to the next, unlike the headcount: a team's meetings
  // tend to share a language.
  const [language, setLanguage] = useState<MeetingLanguage | null>(null);
  const [activeLanguage, setActiveLanguage] = useState<MeetingLanguage | null>(null);
  const [recordingId, setRecordingId] = useState<string | null>(null);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [runToken, setRunToken] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [processError, setProcessError] = useState<string | null>(null);

  const status = useProcessingStatus(activeId, runToken, (final) => {
    // Fires once per run. A failure here belongs to the pipeline, not the UI:
    // the recording is already on disk, so this is recoverable, not lost work.
    if (final.status === "failed") {
      setProcessError(final.error ?? "Processing failed.");
    }
  });

  useEffect(() => {
    setActiveId((id) => (id === deletedMeetingId ? null : id));
  }, [deletedMeetingId]);

  // `recorder.state` only leaves "idle" once the meeting row exists, so this
  // is what stops a double-click from creating two.
  const starting = useRef(false);

  const deviceName = selectedDevice === DEFAULT_DEVICE ? null : selectedDevice;
  const recording = recorder.state === "recording";
  const busy = recorder.state === "starting" || recorder.state === "stopping";
  const processing = status?.status === "processing";
  const completed = status?.status === "completed";
  const failed = status?.status === "failed" || processError !== null;

  const startMeeting = async () => {
    if (starting.current) return;
    starting.current = true;
    setError(null);
    setProcessError(null);
    setActiveId(null);
    try {
      const meeting = await api.createMeeting(title, notes);
      setRecordingId(meeting.id);
      await recorder.start(deviceName, meeting.id);
    } catch (err) {
      setError(api.errorMessage(err));
    } finally {
      starting.current = false;
    }
  };

  const stopMeeting = async () => {
    setError(null);
    const id = recordingId;
    try {
      const summary = await recorder.stop();
      if (!id) {
        setError(
          "The recording stopped, but the meeting it belonged to could not be found. " +
            "The audio is still in the meetings folder — Settings shows where that is.",
        );
        return;
      }
      await api.finalizeRecording(id, deviceName, summary.sample_rate, summary.channels);
      await api.startProcessing(id, speakers, language);
      setRecordingId(null);
      setActiveId(id);
      setActiveSpeakers(speakers);
      setActiveLanguage(language);
      // A headcount belongs to one meeting; carrying it into the next would
      // force the wrong number of speakers onto a meeting nobody set it for.
      setSpeakers(null);
      setRunToken((n) => n + 1);
    } catch (err) {
      setError(api.errorMessage(err));
    }
  };

  const retry = async () => {
    if (!activeId) return;
    setProcessError(null);
    try {
      await api.startProcessing(activeId, activeSpeakers, activeLanguage);
      setRunToken((n) => n + 1);
    } catch (err) {
      setProcessError(api.errorMessage(err));
    }
  };

  return (
    <div className="recording-panel">
      {!setupReady && (
        <Notice kind="warning">
          {missingModels.length} component{missingModels.length === 1 ? "" : "s"} needed for
          transcription and minutes {missingModels.length === 1 ? "isn't" : "aren't"} installed
          yet.{" "}
          <button type="button" className="link" onClick={onOpenSetup}>
            Finish setting up
          </button>{" "}
          whenever you're ready — recording works either way.
        </Notice>
      )}

      <Card title="New meeting">
        <div className="field-row">
          <label className="field grow">
            <span>Meeting title</span>
            <input
              placeholder="Untitled meeting"
              value={title}
              onChange={(e) => setTitle(e.currentTarget.value)}
              disabled={recording || busy}
            />
          </label>
          <label className="field">
            <span>Microphone</span>
            <div className="inline">
              <select
                value={selectedDevice}
                onChange={(e) => setSelectedDevice(e.currentTarget.value)}
                disabled={recording || busy}
                aria-label="Microphone"
              >
                <option value={DEFAULT_DEVICE}>System default microphone</option>
                {recorder.devices.map((device) => (
                  <option key={device.name} value={device.name}>
                    {device.name}
                    {device.is_default ? " (default)" : ""}
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="ghost"
                onClick={() => recorder.refreshDevices()}
                disabled={recording || busy}
              >
                Refresh
              </button>
            </div>
          </label>
        </div>

        <label className="field">
          <span>Notes</span>
          <textarea
            placeholder="Optional — agenda, attendees, anything worth remembering"
            value={notes}
            onChange={(e) => setNotes(e.currentTarget.value)}
            disabled={recording || busy}
          />
        </label>

        {/* Left enabled while recording: the headcount is often only known
            once everyone has arrived, and it is not used until Stop. */}
        {/* Keyed on the run so the field remounts at Stop — back to "Not
            sure" rather than a stale "5 or more" for the next meeting. */}
        <div className="field-row">
          <LanguageField value={language} onChange={setLanguage} disabled={busy} />
          <SpeakerCountField
            key={runToken}
            value={speakers}
            onChange={setSpeakers}
            disabled={busy}
          />
        </div>

        <div className="recording-status">
          {recording ? (
            <>
              <span className="rec-dot" />
              <span className="badge error">Recording</span>
            </>
          ) : (
            <span className="badge muted">{busy ? "Working" : "Ready"}</span>
          )}
          <span className="timer">{timecode(recorder.elapsedMs)}</span>
          {recording && <LevelMeter level={recorder.level} />}
        </div>

        <div className="button-row">
          <button
            type="button"
            className={recording ? "danger" : "primary"}
            disabled={busy}
            onClick={recording ? stopMeeting : startMeeting}
          >
            {recording ? "Stop Meeting" : "Start Meeting"}
          </button>
        </div>

        {recorder.devicesError && <Notice kind="error">{recorder.devicesError}</Notice>}
        {recorder.deviceError && (
          <Notice kind="error">
            The microphone was disconnected during the meeting: {recorder.deviceError}{" "}
            Everything captured before that point has been kept.
          </Notice>
        )}
        {recorder.inputWarning && <Notice kind="warning">{recorder.inputWarning}</Notice>}
        {error && <Notice kind="error">{error}</Notice>}
      </Card>

      {activeId && (
        <Card title="Processing on this machine">
          {processing && (
            <p className="notice">
              <Spinner />
              {status?.stage ?? "Starting"} — {status?.progress ?? 0}%
            </p>
          )}
          <StageChecklist stage={status?.stage ?? null} failed={failed} />

          {status?.warning && <Notice kind="warning">{status.warning}</Notice>}

          {completed && (
            <div className="button-row">
              <button
                type="button"
                className="primary"
                onClick={() => onOpenMeeting(activeId)}
              >
                View transcript and minutes
              </button>
            </div>
          )}

          {failed && (
            <>
              <Notice kind="error">
                {processError ?? status?.error ?? "Processing failed."} The recording
                itself is safe — retry once the cause is fixed.
              </Notice>
              <div className="button-row">
                <button type="button" className="ghost" onClick={retry}>
                  Retry processing
                </button>
                <button
                  type="button"
                  className="ghost"
                  onClick={() => onOpenMeeting(activeId)}
                >
                  Open this meeting
                </button>
              </div>
            </>
          )}

          {processing && (
            <p className="muted">
              Nothing leaves this computer. You can switch tabs; processing continues.
            </p>
          )}
        </Card>
      )}

      <p className="muted footer-note">Local processing · No cloud</p>
    </div>
  );
}
