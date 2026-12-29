-- FairPrice Property: reviews table (run once in Supabase: SQL Editor -> New query -> paste -> Run)
create table if not exists public.reviews (
  id bigint generated always as identity primary key,
  name text not null check (char_length(name) between 2 and 40),
  rating int not null check (rating between 1 and 5),
  comment text not null check (char_length(comment) between 5 and 500),
  created_at timestamptz not null default now()
);

alter table public.reviews enable row level security;

create policy "anyone can read reviews" on public.reviews for select using (true);
create policy "anyone can add a review" on public.reviews for insert with check (true);

grant select, insert on public.reviews to anon;
