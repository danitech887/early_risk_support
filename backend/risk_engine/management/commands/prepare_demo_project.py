from django.core.management import call_command
from django.core.management.base import BaseCommand, CommandError

from risk_engine.ml import artifact_paths, train_model
from risk_engine.models import Student, TermCohort


class Command(BaseCommand):
    help = "Ensure the persistent demo dataset and trained model exist."

    def handle(self, *args, **options):
        if not Student.objects.filter(is_demo=True).exists():
            self.stdout.write("Creating the synthetic demo dataset...")
            self.stdout.flush()
            call_command("generate_demo_data")
        if not TermCohort.objects.filter(is_demo=True).exists():
            raise CommandError("Demo cohort initialization did not create any cohorts.")

        model_path, metadata_path = artifact_paths()
        if not model_path.is_file() or not metadata_path.is_file():
            self.stdout.write("Training the initial synthetic risk model...")
            self.stdout.flush()
            try:
                metadata = train_model()
            except (RuntimeError, ValueError) as exc:
                raise CommandError(str(exc)) from exc
            self.stdout.write(self.style.SUCCESS(
                f"Trained model from {metadata['training_examples']} synthetic records."
            ))
        else:
            self.stdout.write("Persistent demo dataset and trained model are ready.")
