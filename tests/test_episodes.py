import unittest
from clinical_ears.episodes import summarize_events


def window(start, end, label='Coughing_Audios', status='target_detected'):
    return dict(start_seconds=start, end_seconds=end, label=label, status=status, score=.9)


class EpisodeTests(unittest.TestCase):
    def test_adjacent_windows_are_one_bout(self):
        events, episodes = summarize_events([window(i, i+1) for i in range(5)])
        self.assertEqual(len(events), 1)
        self.assertEqual(episodes[0]['event_count'], 1)
        self.assertEqual(episodes[0]['kind'], 'sustained')

    def test_separated_bouts_repeat_within_ten_seconds(self):
        events, episodes = summarize_events([window(0,1), window(1,2, None, 'no_target_detected'), window(2,3)])
        self.assertEqual(len(events), 2)
        self.assertEqual(episodes[0]['kind'], 'repeated')
        self.assertEqual(episodes[0]['active_seconds'], 2)
        self.assertEqual(episodes[0]['duration_seconds'], 3)

    def test_missing_audio_does_not_link_bouts(self):
        _, episodes = summarize_events([window(0,1), window(1,2,None,'stream_unavailable'), window(2,3)])
        self.assertEqual([e['kind'] for e in episodes], ['isolated','isolated'])

    def test_long_gap_and_other_labels(self):
        frames = [window(0,1)] + [window(i,i+1,None,'no_target_detected') for i in range(1,13)]
        frames += [window(13,14), window(14,15,'Sneezing_Audios'), window(15,16,'Moaning_Audios')]
        events, episodes = summarize_events(frames)
        self.assertEqual(len(events), 4)
        self.assertEqual(len(episodes), 3)

    def test_overlap_rejected_not_double_counted(self):
        with self.assertRaises(ValueError):
            summarize_events([window(0,2),window(1,3)])

    def test_nonfinite_time_rejected(self):
        with self.assertRaises(ValueError): summarize_events([window(0,float('nan'))])

    def test_uncertainty_is_not_proof_of_two_separated_bouts(self):
        _,episodes=summarize_events([window(0,1),window(1,2,None,'uncertain'),window(2,3)])
        self.assertEqual([e['kind'] for e in episodes],['isolated','isolated'])

    def test_verified_quiet_gap_can_separate_uncertain_boundaries(self):
        rows=[window(0,1),window(1,2,None,'uncertain'),window(2,3,None,'no_target_detected'),
              window(3,4,None,'uncertain'),window(4,5)]
        _,episodes=summarize_events(rows)
        self.assertEqual(episodes[0]['kind'],'repeated')
        self.assertEqual(episodes[0]['event_count'],2)


if __name__ == '__main__': unittest.main()
