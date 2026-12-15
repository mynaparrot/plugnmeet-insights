package insights

import "testing"

// genericSession implements RealtimeSession only, so it stands for every
// provider that has no participant-text channel of its own.
type genericSession struct {
	contexts []string
}

func (s *genericSession) SendAudio([]byte) error                 { return nil }
func (s *genericSession) SendImage(string, []byte, string) error { return nil }
func (s *genericSession) SendContextText(_, text string, _ bool) error {
	s.contexts = append(s.contexts, text)
	return nil
}
func (s *genericSession) SendToolResult(string, string, string, bool) error { return nil }
func (s *genericSession) Interrupt() error                                  { return nil }
func (s *genericSession) Events() <-chan RealtimeEvent                      { return nil }
func (s *genericSession) Close() error                                      { return nil }

type participantTextSession struct {
	*genericSession
	texts []string
}

func (s *participantTextSession) SendParticipantText(text string) error {
	s.texts = append(s.texts, text)
	return nil
}

func TestSendParticipantTextRoutesToTheParticipantTextChannel(t *testing.T) {
	explicit := &participantTextSession{genericSession: &genericSession{}}
	if err := SendParticipantText(explicit, "how do I spell necessary?"); err != nil {
		t.Fatalf("SendParticipantText: %v", err)
	}
	if len(explicit.texts) != 1 || explicit.texts[0] != "how do I spell necessary?" {
		t.Fatalf("the message must reach the explicit channel: %+v", explicit.texts)
	}
	if len(explicit.contexts) != 0 {
		t.Fatalf("the message must not also become generic context: %+v", explicit.contexts)
	}

	generic := &genericSession{}
	if err := SendParticipantText(generic, "how do I spell necessary?"); err != nil {
		t.Fatalf("SendParticipantText: %v", err)
	}
	if len(generic.contexts) != 1 || generic.contexts[0] != "how do I spell necessary?" {
		t.Fatalf("a session without the channel keeps the generic path: %+v", generic.contexts)
	}
}
